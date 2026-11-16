/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.adk.workflow;

import static com.google.common.base.Strings.nullToEmpty;

import com.google.adk.agents.BaseAgent;
import com.google.adk.agents.InvocationContext;
import com.google.adk.telemetry.Tracing;
import com.google.common.collect.ImmutableList;
import io.opentelemetry.api.common.AttributeKey;
import io.opentelemetry.api.trace.Span;
import io.opentelemetry.api.trace.SpanBuilder;
import io.opentelemetry.api.trace.StatusCode;
import io.opentelemetry.context.Context;
import io.opentelemetry.context.ContextKey;
import io.reactivex.rxjava3.core.Single;
import java.util.List;
import java.util.Optional;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/** Opens the spans Python ADK's schema v1 records for workflow nodes. */
final class NodeTracing {

  private static final String INVOKE_WORKFLOW = "invoke_workflow";
  private static final String INVOKE_NODE = "invoke_node";
  private static final AttributeKey<String> GEN_AI_OPERATION_NAME =
      AttributeKey.stringKey("gen_ai.operation.name");
  private static final AttributeKey<String> GEN_AI_CONVERSATION_ID =
      AttributeKey.stringKey("gen_ai.conversation.id");
  private static final AttributeKey<String> GEN_AI_WORKFLOW_NAME =
      AttributeKey.stringKey("gen_ai.workflow.name");
  private static final AttributeKey<Boolean> GEN_AI_WORKFLOW_NESTED =
      AttributeKey.booleanKey("gen_ai.workflow.nested");
  private static final AttributeKey<List<String>> ASSOCIATED_EVENT_IDS =
      AttributeKey.stringArrayKey("gcp.vertex.agent.associated_event_ids");
  private static final AttributeKey<String> ERROR_TYPE = AttributeKey.stringKey("error.type");

  // Set in a workflow's span, so a workflow started there, even by another runner, is nested.
  private static final ContextKey<Boolean> IN_WORKFLOW = ContextKey.named("adk-in-workflow");

  private NodeTracing() {}

  /**
   * Runs {@code body} in the span Python ADK opens for {@code node}: none for an agent, which opens
   * its own {@code invoke_agent} span; {@code invoke_workflow} for a workflow; {@code invoke_node}
   * for any other node. The span records an error {@code body} signals, or else the failure {@code
   * failure} reads from its result, since a workflow hands a child's failure back as data.
   *
   * @param nested whether a workflow encloses {@code node} in the node tree; a workflow started in
   *     another workflow's span is flagged nested even when this is false
   * @param eventIds the events {@code node} emitted, listed on the span once {@code body} returns
   *     or pauses; an attempt that raises lists none, as in Python ADK
   * @param statusDescription describes the failure {@code failure} reads for the span's ERROR
   *     status
   */
  static <T> Single<T> trace(
      Node node,
      InvocationContext invocationContext,
      boolean nested,
      List<String> eventIds,
      Function<? super T, Optional<Exception>> failure,
      Function<Throwable, String> statusDescription,
      Single<T> body) {
    if (node instanceof BaseAgent) {
      return body;
    }
    return Single.defer(() -> {
      boolean isWorkflow = node instanceof Workflow;
      String operation = isWorkflow ? INVOKE_WORKFLOW : INVOKE_NODE;
      Context parent = Context.current();
      SpanBuilder builder =
          Tracing.getTracer()
              .spanBuilder(operation + " " + node.name())
              .setParent(parent)
              .setAttribute(GEN_AI_OPERATION_NAME, operation);
      String conversationId = conversationId(invocationContext);
      if (conversationId != null) {
        builder.setAttribute(GEN_AI_CONVERSATION_ID, conversationId);
      }
      if (isWorkflow) {
        builder.setAttribute(GEN_AI_WORKFLOW_NAME, node.name());
        if (nested || parent.get(IN_WORKFLOW) != null) {
          builder.setAttribute(GEN_AI_WORKFLOW_NESTED, true);
        }
      }
      Span span = builder.startSpan();
      Context spanContext = parent.with(span);
      if (isWorkflow) {
        spanContext = spanContext.with(IN_WORKFLOW, true);
      }
      // Ends the span before the result goes downstream, so it never outlives its parent.
      return body.compose(Tracing.withContext(spanContext))
          .doOnSuccess(result -> {
            failure
                .apply(result)
                .ifPresent(
                    returned -> recordFailure(span, returned, statusDescription.apply(returned)));
            recordAssociatedEvents(span, eventIds);
            span.end();
          })
          .doOnError(error -> {
            // A node waiting on a child pauses rather than fails.
            if (error instanceof NodeInterruptedException) {
              recordAssociatedEvents(span, eventIds);
            } else {
              recordFailure(span, error, Tracing.failureDescription(error));
            }
            span.end();
          })
          // On a cancel, children end first, so no span outlives its parent.
          .doFinally(span::end);
    });
  }

  /** A trace context the workflow runtime carries between threads without naming OpenTelemetry. */
  static final class TraceContext {
    private final Context context;

    private TraceContext(Context context) {
      this.context = context;
    }

    /** Returns the trace context current on this thread. */
    static TraceContext current() {
      return new TraceContext(Context.current());
    }

    /** Returns a transformer that makes this trace context current for a stream's work. */
    <T> Tracing.ContextTransformer<T> restore() {
      return Tracing.withContext(context);
    }
  }

  /** Describes {@code error} by its message, as Python ADK does for a nested workflow's child. */
  static String messageDescription(Throwable error) {
    return nullToEmpty(error.getMessage());
  }

  private static void recordFailure(Span span, Throwable error, String description) {
    span.recordException(error);
    span.setAttribute(ERROR_TYPE, Tracing.errorType(error));
    span.setStatus(StatusCode.ERROR, description);
  }

  private static void recordAssociatedEvents(Span span, List<String> eventIds) {
    if (!eventIds.isEmpty()) {
      span.setAttribute(ASSOCIATED_EVENT_IDS, ImmutableList.copyOf(eventIds));
    }
  }

  private static @Nullable String conversationId(InvocationContext invocationContext) {
    return invocationContext.session() == null ? null : invocationContext.session().id();
  }
}
