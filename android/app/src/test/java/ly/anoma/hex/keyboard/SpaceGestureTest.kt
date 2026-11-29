package ly.anoma.hex.keyboard

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** The space bar's slide: a sideways swipe switches the layout at once, however quick, and a tap or a short
 * drift never does. */
class SpaceGestureTest {
    private fun gesture() = SpaceGesture(start = 17f, step = 12.6f, stillSlop = 8f)

    @Test fun aQuickSidewaysSwipeSwitches() {
        val g = gesture()
        g.down(100f, 100f, 0L)
        // Faster than SpaceGesture.QUICK_MS: the cursor slide would wait, the layout switch does not.
        assertTrue(g.sideways(125f, 102f))
        assertTrue(g.sideways(75f, 98f))
    }

    @Test fun aShortDriftDoesNotSwitch() {
        val g = gesture()
        g.down(100f, 100f, 0L)
        assertFalse(g.sideways(110f, 101f))
    }

    @Test fun aMostlyVerticalMoveDoesNotSwitch() {
        val g = gesture()
        g.down(100f, 100f, 0L)
        assertFalse(g.sideways(110f, 160f))
    }

    @Test fun aStillPressStillTypesItsSpace() {
        val g = gesture()
        g.down(100f, 100f, 0L)
        assertFalse(g.sideways(100f, 100f))
        assertTrue(g.still)
        assertTrue(g.up())
    }
}
