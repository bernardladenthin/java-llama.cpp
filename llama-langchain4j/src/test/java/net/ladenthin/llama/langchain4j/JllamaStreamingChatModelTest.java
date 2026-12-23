// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.langchain4j;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.contains;
import static org.hamcrest.Matchers.empty;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.nullValue;
import static org.hamcrest.Matchers.sameInstance;
import static org.junit.jupiter.api.Assertions.assertThrows;

import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.CompleteToolCall;
import dev.langchain4j.model.chat.response.PartialResponse;
import dev.langchain4j.model.chat.response.PartialResponseContext;
import dev.langchain4j.model.chat.response.PartialThinking;
import dev.langchain4j.model.chat.response.PartialThinkingContext;
import dev.langchain4j.model.chat.response.PartialToolCall;
import dev.langchain4j.model.chat.response.PartialToolCallContext;
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * The streaming adapter's error policy, driven without a model through its chunk-stream seam: an
 * exception a handler method throws goes to {@code onError}, and the stream goes on -- what
 * langchain4j's own providers do ({@code InternalStreamingChatResponseHandlerUtils}). Until
 * 2026-11-30 an exception of {@code onCompleteResponse} escaped {@code chat()} to its caller, and one
 * of a partial callback aborted the generation. An exception of {@code onError} itself is thrown from
 * {@code chat()} by langchain4j since 1.25.0, after the stream.
 */
class JllamaStreamingChatModelTest {

    private static final ChatRequest REQUEST =
            ChatRequest.builder().messages(UserMessage.from("Hi")).build();

    private static String content(String text) {
        return "{\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                + text + "\"},\"finish_reason\":null}]}";
    }

    private static String thinking(String text) {
        return "{\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":"
                + "{\"reasoning_content\":\"" + text + "\"},\"finish_reason\":null}]}";
    }

    private static String toolCall(int index, String name, String arguments) {
        return "{\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{"
                + "\"index\":" + index + ",\"id\":\"call-" + index + "\",\"type\":\"function\",\"function\":{"
                + "\"name\":\"" + name + "\",\"arguments\":\"" + arguments + "\"}}]},\"finish_reason\":null}]}";
    }

    private static String finish(String reason) {
        return "{\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
                + reason + "\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}";
    }

    private static JllamaStreamingChatModel streaming(String... chunks) {
        return new JllamaStreamingChatModel((parameters, sink) -> Arrays.asList(chunks).forEach(sink));
    }

    /** Records every event; each callback named in {@code failing} throws after recording. */
    private static final class Handler implements StreamingChatResponseHandler {
        final List<String> events = new ArrayList<>();
        final List<Throwable> errors = new ArrayList<>();
        final List<String> failing;
        final RuntimeException failure = new IllegalStateException("the handler failed");
        ChatResponse response;

        Handler(String... failing) {
            this.failing = Arrays.asList(failing);
        }

        private void record(String event, String callback) {
            events.add(event);
            if (failing.contains(callback)) {
                throw failure;
            }
        }

        @Override
        public void onPartialResponse(String partialResponse) {
            record("text:" + partialResponse, "onPartialResponse");
        }

        @Override
        public void onPartialThinking(PartialThinking partialThinking) {
            record("thinking:" + partialThinking.text(), "onPartialThinking");
        }

        @Override
        public void onPartialToolCall(PartialToolCall partialToolCall) {
            record("partial:" + partialToolCall.index(), "onPartialToolCall");
        }

        @Override
        public void onCompleteToolCall(CompleteToolCall completeToolCall) {
            record("complete:" + completeToolCall.index(), "onCompleteToolCall");
        }

        @Override
        public void onCompleteResponse(ChatResponse completeResponse) {
            response = completeResponse;
            record("done", "onCompleteResponse");
        }

        @Override
        public void onError(Throwable error) {
            errors.add(error);
            record("error", "onError");
        }
    }

    @Test
    void anExceptionOfOnCompleteResponseGoesToOnErrorAndNotToTheCaller() {
        Handler handler = new Handler("onCompleteResponse");
        streaming(content("Hello"), finish("stop")).chat(REQUEST, handler);
        assertThat(handler.events, contains("text:Hello", "done", "error"));
        assertThat(handler.errors, contains(sameInstance(handler.failure)));
    }

    @Test
    void anExceptionOfAPartialResponseIsReportedAndTheStreamGoesOn() {
        Handler handler = new Handler("onPartialResponse");
        streaming(content("Hel"), content("lo"), finish("stop")).chat(REQUEST, handler);
        assertThat(handler.events, contains("text:Hel", "error", "text:lo", "error", "done"));
        assertThat(handler.response.aiMessage().text(), is("Hello"));
        assertThat(handler.errors.size(), is(2));
    }

    @Test
    void anExceptionOfAPartialThinkingIsReportedAndTheStreamGoesOn() {
        Handler handler = new Handler("onPartialThinking");
        streaming(thinking("hmm"), content("Hi"), finish("stop")).chat(REQUEST, handler);
        assertThat(handler.events, contains("thinking:hmm", "error", "text:Hi", "done"));
        assertThat(handler.response.aiMessage().thinking(), is("hmm"));
    }

    @Test
    void anExceptionOfAToolCallEventIsReportedAndTheCallsStillReachTheResponse() {
        Handler handler = new Handler("onPartialToolCall", "onCompleteToolCall");
        streaming(toolCall(0, "get", "{}"), toolCall(1, "set", "{}"), finish("tool_calls"))
                .chat(REQUEST, handler);
        assertThat(
                handler.events,
                contains("partial:0", "error", "complete:0", "error", "partial:1", "error", "complete:1",
                        "error", "done"));
        assertThat(handler.response.aiMessage().toolExecutionRequests().size(), is(2));
    }

    @Test
    void anExceptionOfOnErrorItselfDoesNotEndTheStreamAndChatThrowsItAfterwards() {
        Handler handler = new Handler("onPartialResponse", "onError", "onCompleteResponse");
        JllamaStreamingChatModel model = streaming(content("a"), content("b"), finish("stop"));
        // langchain4j's contract since 1.25.0: what onError throws on the calling thread comes out of chat()
        RuntimeException thrown = assertThrows(IllegalStateException.class, () -> model.chat(REQUEST, handler));
        assertThat(thrown, is(sameInstance(handler.failure)));
        assertThat(handler.events, contains("text:a", "error", "text:b", "error", "done", "error"));
    }

    @Test
    void anExceptionOfOnErrorDoesNotLeaveDoChat() {
        Handler handler = new Handler("onPartialResponse", "onError");
        // without the guard langchain4j puts around chat(): the adapter itself logs and drops it
        streaming(content("a"), content("b"), finish("stop")).doChat(REQUEST, handler);
        assertThat(handler.events, contains("text:a", "error", "text:b", "error", "done"));
    }

    @Test
    void aFailedStreamIsReportedOnceAndNoResponseFollows() {
        Handler handler = new Handler();
        RuntimeException broken = new IllegalStateException("the native stream failed");
        new JllamaStreamingChatModel((parameters, sink) -> {
                    sink.accept(content("Hi"));
                    throw broken;
                })
                .chat(REQUEST, handler);
        assertThat(handler.events, contains("text:Hi", "error"));
        assertThat(handler.errors, contains(sameInstance(broken)));
        assertThat(handler.response, is(nullValue()));
    }

    @Test
    void aFailedStreamWhoseOnErrorThrowsIsReportedOnceAndChatThrowsTheHandlersException() {
        Handler handler = new Handler("onError");
        JllamaStreamingChatModel model = new JllamaStreamingChatModel((parameters, sink) -> {
            throw new IllegalStateException("the native stream failed");
        });
        RuntimeException thrown = assertThrows(IllegalStateException.class, () -> model.chat(REQUEST, handler));
        assertThat(thrown, is(sameInstance(handler.failure)));
        assertThat(handler.events, contains("error"));
    }

    @Test
    void aHandlerWithoutFailuresSeesNoError() {
        Handler handler = new Handler();
        streaming(content("Hi"), finish("stop")).chat(REQUEST, handler);
        assertThat(handler.errors, is(empty()));
        assertThat(handler.events, contains("text:Hi", "done"));
    }

    /**
     * A handler that overrides only the overloads with a context -- langchain4j's own providers call
     * those, and the old ones are their defaults -- gets every partial event, and each context carries
     * the stream's handle (TODO K1: the adapter called the old overloads only, so such a handler got
     * nothing).
     */
    @Test
    void aHandlerOfTheContextOverloadsGetsEveryPartialEvent() {
        List<String> events = new ArrayList<>();
        StreamingChatResponseHandler handler = new StreamingChatResponseHandler() {
            @Override
            public void onPartialResponse(PartialResponse partialResponse, PartialResponseContext context) {
                events.add("text:" + partialResponse.text() + ":" + (context.streamingHandle() != null));
            }

            @Override
            public void onPartialThinking(PartialThinking partialThinking, PartialThinkingContext context) {
                events.add("thinking:" + partialThinking.text() + ":" + (context.streamingHandle() != null));
            }

            @Override
            public void onPartialToolCall(PartialToolCall partialToolCall, PartialToolCallContext context) {
                events.add("partial:" + partialToolCall.index() + ":" + (context.streamingHandle() != null));
            }

            @Override
            public void onCompleteResponse(ChatResponse completeResponse) {
                events.add("done");
            }

            @Override
            public void onError(Throwable error) {
                events.add("error:" + error);
            }
        };
        streaming(thinking("hm"), content("Hello"), toolCall(0, "get", "{}"), finish("tool_calls"))
                .chat(REQUEST, handler);
        assertThat(events, contains("thinking:hm:true", "text:Hello:true", "partial:0:true", "done"));
    }

    /**
     * {@code streamingHandle().cancel()} stops the stream: the native stream is left (its sink throws),
     * no further event reaches the handler -- neither a partial, nor the final response, nor an error --
     * and the handle says it is cancelled (TODO K1: cancel() threw UnsupportedFeatureException).
     */
    @Test
    void cancellingTheStreamingHandleStopsTheStreamWithoutAnotherEvent() {
        List<String> events = new ArrayList<>();
        List<String> delivered = new ArrayList<>();
        List<Boolean> cancelled = new ArrayList<>();
        StreamingChatResponseHandler handler = new StreamingChatResponseHandler() {
            @Override
            public void onPartialResponse(PartialResponse partialResponse, PartialResponseContext context) {
                events.add("text:" + partialResponse.text());
                if (partialResponse.text().equals("two")) {
                    context.streamingHandle().cancel();
                    cancelled.add(context.streamingHandle().isCancelled());
                }
            }

            @Override
            public void onCompleteResponse(ChatResponse completeResponse) {
                events.add("done");
            }

            @Override
            public void onError(Throwable error) {
                events.add("error:" + error);
            }
        };
        boolean[] leftEarly = {true};
        new JllamaStreamingChatModel((parameters, sink) -> {
                    for (String chunk : Arrays.asList(content("one"), content("two"), content("three"), finish("stop"))) {
                        sink.accept(chunk);
                        delivered.add(chunk);
                    }
                    leftEarly[0] = false;
                })
                .chat(REQUEST, handler);
        assertThat(events, contains("text:one", "text:two"));
        assertThat(cancelled, contains(true));
        assertThat("the sink must throw to leave the native stream", leftEarly[0], is(true));
        assertThat(delivered.size(), is(1));
    }

    /** A cancel in the onCompleteToolCall of the stream's end sends no final response either. */
    @Test
    void cancellingInTheLastCompleteToolCallSendsNoFinalResponse() {
        List<String> events = new ArrayList<>();
        StreamingChatResponseHandler handler = new StreamingChatResponseHandler() {
            @Override
            public void onPartialToolCall(PartialToolCall partialToolCall, PartialToolCallContext context) {
                events.add("partial");
                handles.add(context.streamingHandle());
            }

            @Override
            public void onCompleteToolCall(CompleteToolCall completeToolCall) {
                events.add("complete");
                handles.get(0).cancel();
            }

            @Override
            public void onCompleteResponse(ChatResponse completeResponse) {
                events.add("done");
            }

            @Override
            public void onError(Throwable error) {
                events.add("error:" + error);
            }

            private final List<dev.langchain4j.model.chat.response.StreamingHandle> handles = new ArrayList<>();
        };
        streaming(toolCall(0, "get", "{}"), finish("tool_calls")).chat(REQUEST, handler);
        assertThat(events, contains("partial", "complete"));
    }
}
