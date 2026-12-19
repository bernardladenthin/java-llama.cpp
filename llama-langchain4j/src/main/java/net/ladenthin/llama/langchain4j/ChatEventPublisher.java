// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.langchain4j;

import dev.langchain4j.model.chat.response.ChatModelStreamingEvent;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.CompleteResponse;
import dev.langchain4j.model.chat.response.CompleteToolCall;
import dev.langchain4j.model.chat.response.PartialResponse;
import dev.langchain4j.model.chat.response.PartialResponseContext;
import dev.langchain4j.model.chat.response.PartialThinking;
import dev.langchain4j.model.chat.response.PartialThinkingContext;
import dev.langchain4j.model.chat.response.PartialToolCall;
import dev.langchain4j.model.chat.response.PartialToolCallContext;
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler;
import dev.langchain4j.model.chat.response.StreamingHandle;
import java.util.Objects;
import java.util.Queue;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.Flow;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Consumer;

/**
 * The {@code Flow.Publisher} of {@code StreamingChatModel.chat(ChatRequest)} over the handler API: cold, so
 * every subscriber starts a generation of its own on a daemon thread. Events are buffered and handed to
 * the subscriber only as far as it requested them (the generation itself is not slowed: it is bounded by
 * the request's token limit); a cancel stops the generation at its next event and ends the signals.
 */
final class ChatEventPublisher implements Flow.Publisher<ChatModelStreamingEvent> {

    /** The name of the threads that run a subscriber's generation. */
    static final String THREAD_NAME = "jllama-langchain4j-stream";

    private final Consumer<StreamingChatResponseHandler> generation;

    /**
     * Creates a publisher.
     *
     * @param generation runs one generation into the handler, on the calling thread
     */
    ChatEventPublisher(Consumer<StreamingChatResponseHandler> generation) {
        this.generation = Objects.requireNonNull(generation, "generation");
    }

    @Override
    public void subscribe(Flow.Subscriber<? super ChatModelStreamingEvent> subscriber) {
        Objects.requireNonNull(subscriber, "subscriber");
        Subscription subscription = new Subscription(subscriber);
        subscriber.onSubscribe(subscription);
        Thread thread = new Thread(() -> generation.accept(subscription.handler()), THREAD_NAME);
        thread.setDaemon(true);
        thread.start();
    }

    /** One subscriber's signals: a buffer drained as far as it requested, serialised by a work counter. */
    private static final class Subscription implements Flow.Subscription {

        private final Flow.Subscriber<? super ChatModelStreamingEvent> subscriber;
        private final Queue<ChatModelStreamingEvent> buffer = new ConcurrentLinkedQueue<>();
        private final AtomicLong demand = new AtomicLong();
        private final AtomicInteger work = new AtomicInteger();
        private volatile boolean cancelled;
        private volatile boolean finished;
        private volatile Throwable failure;
        private volatile Throwable requestError;
        private boolean terminated;

        Subscription(Flow.Subscriber<? super ChatModelStreamingEvent> subscriber) {
            this.subscriber = subscriber;
        }

        @Override
        public void request(long n) {
            if (n <= 0) {
                // Reactive Streams rule 3.9: an error at once, before anything buffered
                requestError = new IllegalArgumentException("a request must be positive, got " + n);
                drain();
                return;
            }
            demand.getAndAccumulate(n, (current, added) -> {
                long sum = current + added;
                return sum < 0 ? Long.MAX_VALUE : sum;
            });
            drain();
        }

        @Override
        public void cancel() {
            cancelled = true;
            buffer.clear();
        }

        private void emit(ChatModelStreamingEvent event) {
            if (!cancelled) {
                buffer.add(event);
                drain();
            }
        }

        private void fail(Throwable error) {
            if (failure == null) {
                failure = error;
            }
            finished = true;
            drain();
        }

        private void finish() {
            finished = true;
            drain();
        }

        private void drain() {
            if (work.getAndIncrement() != 0) {
                return;
            }
            int missed = 1;
            do {
                deliver();
                missed = work.addAndGet(-missed);
            } while (missed != 0);
        }

        /** Hands out what is requested, then the end once the buffer is empty; runs on one thread at a time. */
        private void deliver() {
            while (!cancelled && !terminated) {
                if (requestError != null) {
                    terminate(requestError);
                    return;
                }
                if (demand.get() == 0) {
                    break;
                }
                ChatModelStreamingEvent event = buffer.poll();
                if (event == null) {
                    break;
                }
                demand.decrementAndGet();
                try {
                    subscriber.onNext(event);
                } catch (RuntimeException | Error e) {
                    // Reactive Streams rule 2.13: a subscriber that throws counts as cancelled
                    cancel();
                    return;
                }
            }
            if (!cancelled && !terminated && finished && buffer.isEmpty()) {
                terminate(failure);
            }
        }

        private void terminate(Throwable error) {
            terminated = true;
            buffer.clear();
            if (error != null) {
                subscriber.onError(error);
            } else {
                subscriber.onComplete();
            }
        }

        /** The handler the generation writes into; it stops the generation once the subscriber cancelled. */
        StreamingChatResponseHandler handler() {
            return new StreamingChatResponseHandler() {
                @Override
                public void onPartialResponse(String partialResponse) {
                    emit(new PartialResponse(partialResponse));
                }

                @Override
                public void onPartialResponse(PartialResponse partialResponse, PartialResponseContext context) {
                    stopIfCancelled(context.streamingHandle());
                    emit(partialResponse);
                }

                @Override
                public void onPartialThinking(PartialThinking partialThinking) {
                    emit(partialThinking);
                }

                @Override
                public void onPartialThinking(PartialThinking partialThinking, PartialThinkingContext context) {
                    stopIfCancelled(context.streamingHandle());
                    emit(partialThinking);
                }

                @Override
                public void onPartialToolCall(PartialToolCall partialToolCall) {
                    emit(partialToolCall);
                }

                @Override
                public void onPartialToolCall(PartialToolCall partialToolCall, PartialToolCallContext context) {
                    stopIfCancelled(context.streamingHandle());
                    emit(partialToolCall);
                }

                @Override
                public void onCompleteToolCall(CompleteToolCall completeToolCall) {
                    emit(completeToolCall);
                }

                @Override
                public void onCompleteResponse(ChatResponse completeResponse) {
                    emit(new CompleteResponse(completeResponse));
                    finish();
                }

                @Override
                public void onError(Throwable error) {
                    fail(error);
                }
            };
        }

        private void stopIfCancelled(StreamingHandle handle) {
            if (cancelled) {
                handle.cancel();
            }
        }
    }
}
