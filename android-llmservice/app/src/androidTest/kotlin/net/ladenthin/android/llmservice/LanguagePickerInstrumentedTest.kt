// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.android.llmservice

import android.app.LocaleManager
import android.content.Context
import android.content.res.Configuration
import android.os.LocaleList
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.v2.createEmptyComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import java.util.Locale
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The flag picker sets the platform's per-app language: the choice reaches [LocaleManager], the
 * recreated activity shows it, and the [ChatViewModel] survives. Needs no model.
 */
@RunWith(AndroidJUnit4::class)
class LanguagePickerInstrumentedTest {

    @get:Rule
    val compose = createEmptyComposeRule()

    private val context: Context = ApplicationProvider.getApplicationContext()
    private val localeManager: LocaleManager = context.getSystemService(LocaleManager::class.java)

    @Before
    @After
    fun followTheDeviceLanguage() {
        localeManager.applicationLocales = LocaleList.getEmptyLocaleList()
    }

    @Test
    fun pickingALanguageRecreatesTheActivityInItAndKeepsTheViewModel() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            lateinit var before: ChatViewModel
            scenario.onActivity { before = it.chatViewModel }

            // The tag is on the text inside the button, which the merged tree drops.
            compose.onNodeWithTag("languageButton", useUnmergedTree = true).performClick()
            compose.onNodeWithText("Deutsch", substring = true).performClick()

            val german = context.createConfigurationContext(
                Configuration(context.resources.configuration).apply { setLocale(Locale.GERMAN) },
            ).getString(R.string.action_choose_model)
            compose.waitUntil(RECREATION_TIMEOUT_MS) {
                compose.onAllNodes(hasText(german)).fetchSemanticsNodes(atLeastOneRootRequired = false).isNotEmpty()
            }

            assertEquals("de", localeManager.applicationLocales.toLanguageTags())
            scenario.onActivity { assertSame(before, it.chatViewModel) }
        }
    }

    private companion object {
        const val RECREATION_TIMEOUT_MS = 30_000L
    }
}
