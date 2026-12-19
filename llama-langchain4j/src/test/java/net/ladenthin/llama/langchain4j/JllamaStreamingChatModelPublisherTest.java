// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.langchain4j;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.instanceOf;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.lessThan;

import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.model.chat.StreamingChatModelHelper;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatModelStreamingEvent;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.CompleteResponse;
import dev.langchain4j.model.chat.response.PartialResponse;
import dev.langchain4j.model.chat.response.PartialThinking;
import java.util.List;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Flow;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

/**
 * The {@code Flow.Publisher} form of the streaming adapter ({@code StreamingChatModel.chat(ChatRequest)}),
 * which langchain4j's own {@code StreamingChatModelHelper.chatAsync} subscribes to. Until 2026-12-06 the
 * adapter left it to langchain4j's default, which fails with {@code AsyncNotSupportedException}, so neither
 * worked (TODO K4).
 */
@Timeout(value = 30, unit = TimeUnit.SECONDS)
class JllamaStreamingChatModelPublisherTest {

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

    private static String finish() {
        return "{\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],"
                + "\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}";
    }

    /** Records every signal; requests nothing on its own. */
    private static final class Recorder implements Flow.Subscriber<ChatModelStreamingEvent> {
        final BlockingQueue<Object> signals = new LinkedBlockingQueue<>();
        volatile Flow.Subscription subscription;
        final CountDownLatch subscribed = new CountDownLatch(1);

        @Override
        public void onSubscribe(Flow.Subscription s) {
            subscription = s;
            subscribed.countDown();
        }

        @Override
        public void onNext(ChatModelStreamingEvent event) {
            signals.add(event);
        }

        @Override
        public void onError(Throwable t) {
            signals.add(t);
        }

        @Override
        public void onComplete() {
            signals.add("complete");
        }

        Object next() throws InterruptedException {
            Object signal = signals.poll(10, TimeUnit.SECONDS);
            if (signal == null) {
                throw new AssertionError("no signal within 10 s");
            }
            return signal;
        }
    }

    @Test
    void theHelpersFutureCompletesWithTheWholeResponse() throws Exception {
        JllamaStreamingChatModel model = new JllamaStreamingChatModel(
                (parameters, sink) -> List.of(content("Hel"), content("lo"), finish()).forEach(sink));
        ChatResponse response =
                StreamingChatModelHelper.chatAsync(model, REQUEST).get(10, TimeUnit.SECONDS);
        assertThat(response.aiMessage().text(), is("Hello"));
    }

    @Test
    void eventsArriveAsDemandedThenTheResponseAndTheEnd() throws Exception {
        JllamaStreamingChatModel model = new JllamaStreamingChatModel((parameters, sink) ->
                List.of(thinking("hmm"), content("Hel"), content("lo"), finish()).forEach(sink));
        Recorder recorder = new Recorder();
        model.chat(REQUEST).subscribe(recorder);
        assertThat(recorder.subscribed.await(10, TimeUnit.SECONDS), is(true));
        // nothing before a request: the generation buffers, the subscriber is not called
        Thread.sleep(200);
        assertThat(recorder.signals.isEmpty(), is(true));

        recorder.subscription.request(1);
        assertThat(((PartialThinking) recorder.next()).text(), is("hmm"));
        Thread.sleep(100);
        assertThat(recorder.signals.isEmpty(), is(true));

        recorder.subscription.request(Long.MAX_VALUE);
        assertThat(((PartialResponse) recorder.next()).text(), is("Hel"));
        assertThat(((PartialResponse) recorder.next()).text(), is("lo"));
        CompleteResponse complete = (CompleteResponse) recorder.next();
        assertThat(complete.chatResponse().aiMessage().text(), is("Hello"));
        assertThat(complete.chatResponse().aiMessage().thinking(), is("hmm"));
        assertThat(recorder.next(), is("complete"));
    }

    @Test
    void aCancelStopsTheGenerationAndEndsTheEvents() throws Exception {
        AtomicInteger chunksTaken = new AtomicInteger();
        CountDownLatch stopped = new CountDownLatch(1);
        JllamaStreamingChatModel model = new JllamaStreamingChatModel((parameters, sink) -> {
            try {
                for (int i = 0; i < 1000; i++) {
                    chunksTaken.incrementAndGet();
                    sink.accept(content("x"));
                    Thread.sleep(2);
                }
                sink.accept(finish());
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            } finally {
                stopped.countDown();
            }
        });
        Recorder recorder = new Recorder();
        model.chat(REQUEST).subscribe(recorder);
        assertThat(recorder.subscribed.await(10, TimeUnit.SECONDS), is(true));
        recorder.subscription.request(1);
        assertThat(recorder.next(), instanceOf(PartialResponse.class));
        recorder.subscription.cancel();
        assertThat("the generation ends after a cancel", stopped.await(10, TimeUnit.SECONDS), is(true));
        assertThat(chunksTaken.get(), lessThan(1000));
        recorder.subscription.request(Long.MAX_VALUE);
        Thread.sleep(200);
        assertThat("no signal after a cancel", recorder.signals.isEmpty(), is(true));
    }

    @Test
    void aRequestOfNoEventsIsAnError() throws Exception {
        JllamaStreamingChatModel model = new JllamaStreamingChatModel(
                (parameters, sink) -> List.of(content("Hi"), finish()).forEach(sink));
        Recorder recorder = new Recorder();
        model.chat(REQUEST).subscribe(recorder);
        assertThat(recorder.subscribed.await(10, TimeUnit.SECONDS), is(true));
        recorder.subscription.request(0);
        // Reactive Streams rule 3.9
        assertThat(recorder.next(), instanceOf(IllegalArgumentException.class));
    }

    @Test
    void aFailedGenerationIsTheSubscribersError() throws Exception {
        IllegalStateException failure = new IllegalStateException("native stream failed");
        JllamaStreamingChatModel model = new JllamaStreamingChatModel((parameters, sink) -> {
            sink.accept(content("Hi"));
            throw failure;
        });
        Recorder recorder = new Recorder();
        model.chat(REQUEST).subscribe(recorder);
        assertThat(recorder.subscribed.await(10, TimeUnit.SECONDS), is(true));
        recorder.subscription.request(Long.MAX_VALUE);
        List<Object> signals = new CopyOnWriteArrayList<>();
        signals.add(recorder.next());
        signals.add(recorder.next());
        assertThat(signals.get(0), instanceOf(PartialResponse.class));
        assertThat(((Throwable) signals.get(1)).getMessage(), is("native stream failed"));
        assertThat(recorder.signals.poll(200, TimeUnit.MILLISECONDS) == null, is(true));
    }

    @Test
    void everySubscriberGetsAGenerationOfItsOwn() throws Exception {
        AtomicInteger generations = new AtomicInteger();
        JllamaStreamingChatModel model = new JllamaStreamingChatModel((parameters, sink) -> {
            generations.incrementAndGet();
            List.of(content("Hi"), finish()).forEach(sink);
        });
        Flow.Publisher<ChatModelStreamingEvent> publisher = model.chat(REQUEST);
        for (int i = 0; i < 2; i++) {
            Recorder recorder = new Recorder();
            publisher.subscribe(recorder);
            assertThat(recorder.subscribed.await(10, TimeUnit.SECONDS), is(true));
            recorder.subscription.request(Long.MAX_VALUE);
            List<Object> signals = new CopyOnWriteArrayList<>();
            for (int j = 0; j < 3; j++) {
                signals.add(recorder.next());
            }
            assertThat(signals.get(2), is("complete"));
        }
        assertThat(generations.get(), is(2));
    }

    @Test
    void aSubscriberWhoseOnNextThrowsIsCancelledAndTheGenerationStops() throws Exception {
        // Reactive Streams rule 2.13: the subscription counts as cancelled; no signal after it
        CountDownLatch stopped = new CountDownLatch(1);
        AtomicInteger chunksTaken = new AtomicInteger();
        JllamaStreamingChatModel model = new JllamaStreamingChatModel((parameters, sink) -> {
            try {
                for (int i = 0; i < 1000; i++) {
                    chunksTaken.incrementAndGet();
                    sink.accept(content("x"));
                }
                sink.accept(finish());
            } finally {
                stopped.countDown();
            }
        });
        List<Object> signals = new CopyOnWriteArrayList<>();
        model.chat(REQUEST).subscribe(new Flow.Subscriber<ChatModelStreamingEvent>() {
            @Override
            public void onSubscribe(Flow.Subscription s) {
                s.request(Long.MAX_VALUE);
            }

            @Override
            public void onNext(ChatModelStreamingEvent event) {
                signals.add(event);
                throw new IllegalStateException("subscriber failed");
            }

            @Override
            public void onError(Throwable t) {
                signals.add(t);
            }

            @Override
            public void onComplete() {
                signals.add("complete");
            }
        });
        assertThat(stopped.await(10, TimeUnit.SECONDS), is(true));
        Thread.sleep(200);
        assertThat(signals.size(), is(1));
        assertThat(chunksTaken.get(), lessThan(1000));
    }
}
