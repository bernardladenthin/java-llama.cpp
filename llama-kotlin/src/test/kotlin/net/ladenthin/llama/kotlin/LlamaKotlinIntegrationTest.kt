// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.kotlin

import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import net.ladenthin.llama.LlamaModel
import net.ladenthin.llama.args.PoolingType
import net.ladenthin.llama.parameters.InferenceParameters
import net.ladenthin.llama.parameters.ModelParameters
import net.ladenthin.llama.value.Pair
import org.hamcrest.MatcherAssert.assertThat
import org.hamcrest.Matchers.`is`
import org.hamcrest.Matchers.greaterThan
import org.hamcrest.Matchers.lessThan
import org.junit.jupiter.api.AfterAll
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.BeforeAll
import org.junit.jupiter.api.Test

/**
 * The coroutine façade against a real model (TODO K7): the other tests drive its seams with fakes.
 * `-Dnet.ladenthin.llama.kotlin.model` names a chat model (CI: the Qwen3-0.6B of the langchain4j
 * integration job), `-Dnet.ladenthin.llama.kotlin.embedding.model` an embedding model; each case
 * self-skips without its model, and the CI job fails when one skipped. The chat model is loaded with
 * one slot, so a request that leaked its slot would leave the next one waiting.
 */
class LlamaKotlinIntegrationTest {

    companion object {
        private var model: LlamaModel? = null

        private fun modelPath(property: String): String? {
            val path = System.getProperty(property)
            return if (path != null && File(path).exists()) path else null
        }

        @JvmStatic
        @BeforeAll
        fun load() {
            val path = modelPath("net.ladenthin.llama.kotlin.model") ?: return
            model = LlamaModel(
                ModelParameters().setModel(path).setCtxSize(1024).setGpuLayers(0).setFit(false).setParallel(1),
            )
        }

        @JvmStatic
        @AfterAll
        fun close() {
            model?.close()
        }
    }

    private fun chatModel(): LlamaModel {
        val loaded = model
        assumeTrue(loaded != null, "no chat model (-Dnet.ladenthin.llama.kotlin.model)")
        return loaded!!
    }

    @Test
    fun aFlowTakenEarlyReleasesItsSlotForTheNextRequest() = runBlocking {
        val llama = chatModel()
        val first = withTimeout(60_000) {
            llama.generateFlow(InferenceParameters("Once upon a time").withNPredict(200))
                .flowOn(Dispatchers.IO)
                .take(1)
                .toList()
        }
        assertThat(first.size, `is`(1))
        // one slot: a generation the flow left running would hold it until its 200 tokens are done
        val text = withTimeout(60_000) {
            llama.completeSuspend(InferenceParameters("The capital of France is").withNPredict(4))
        }
        assertThat(text.isEmpty(), `is`(false))
    }

    @Test
    fun aChatFlowStreamsTheTokensOfTheChatAnswer() = runBlocking {
        val llama = chatModel()
        val messages = listOf(Pair("user", "Say hello."))
        // without thinking: Qwen3 would spend the eight tokens in a thinking block, which is no content
        val parameters = InferenceParameters("").withMessages("You are terse.", messages).withNPredict(8)
            .withChatTemplateKwargs(mapOf("enable_thinking" to "false"))
        val streamed = withTimeout(60_000) {
            llama.generateChatFlow(parameters).flowOn(Dispatchers.IO).toList().joinToString("") { it.text }
        }
        val whole = withTimeout(60_000) { llama.chatCompleteTextSuspend(parameters) }
        assertThat(streamed.isEmpty(), `is`(false))
        assertThat(whole.isEmpty(), `is`(false))
    }

    @Test
    fun cancellingCompleteSuspendStopsTheGenerationPromptly() = runBlocking {
        val llama = chatModel()
        val job = launch(Dispatchers.Default) {
            llama.completeSuspend(InferenceParameters("Count from one to one thousand:").withNPredict(900))
        }
        delay(500)
        val started = System.nanoTime()
        withTimeout(30_000) { job.cancelAndJoin() }
        val millis = (System.nanoTime() - started) / 1_000_000
        // 900 tokens take far longer on a CPU runner; the token stops the native loop at its next token
        assertThat(millis, lessThan(10_000L))
        val text = withTimeout(60_000) {
            llama.completeSuspend(InferenceParameters("The capital of France is").withNPredict(4))
        }
        assertThat(text.isEmpty(), `is`(false))
    }

    @Test
    fun embedSuspendAnswersTheVectorOfEmbed() = runBlocking {
        val path = modelPath("net.ladenthin.llama.kotlin.embedding.model")
        assumeTrue(path != null, "no embedding model (-Dnet.ladenthin.llama.kotlin.embedding.model)")
        LlamaModel(
            ModelParameters().setModel(path!!).setCtxSize(512).setGpuLayers(0).setFit(false).enableEmbedding()
                .setPoolingType(PoolingType.MEAN),
        ).use { embedding ->
            val suspended = embedding.embedSuspend("A sentence to embed.")
            assertThat(suspended.size, greaterThan(0))
            assertThat(suspended.toList(), `is`(embedding.embed("A sentence to embed.").toList()))
        }
    }
}
