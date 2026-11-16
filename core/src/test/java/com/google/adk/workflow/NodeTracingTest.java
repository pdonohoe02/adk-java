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

import static com.google.adk.testing.TestUtils.createFunctionCallLlmResponse;
import static com.google.adk.testing.TestUtils.createTestAgentBuilder;
import static com.google.adk.testing.TestUtils.createTestLlm;
import static com.google.adk.testing.TestUtils.createTextLlmResponse;
import static com.google.adk.testing.WorkflowTestNodes.dispatcher;
import static com.google.adk.testing.WorkflowTestNodes.emitter;
import static com.google.adk.testing.WorkflowTestNodes.throwing;
import static com.google.adk.testing.WorkflowTestNodes.workflow;
import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.MoreCollectors.onlyElement;
import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static java.util.concurrent.TimeUnit.SECONDS;

import com.google.adk.agents.BaseAgent;
import com.google.adk.agents.Context;
import com.google.adk.agents.LlmAgent;
import com.google.adk.agents.LoopAgent;
import com.google.adk.agents.SequentialAgent;
import com.google.adk.apps.App;
import com.google.adk.events.Event;
import com.google.adk.runner.Runner;
import com.google.adk.sessions.Session;
import com.google.adk.sessions.SessionKey;
import com.google.adk.telemetry.Tracing;
import com.google.adk.testing.TestNode;
import com.google.adk.testing.TestUtils.EchoTool;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import com.google.genai.types.Content;
import com.google.genai.types.Part;
import io.opentelemetry.api.common.AttributeKey;
import io.opentelemetry.api.trace.StatusCode;
import io.opentelemetry.api.trace.Tracer;
import io.opentelemetry.sdk.testing.junit4.OpenTelemetryRule;
import io.opentelemetry.sdk.trace.data.SpanData;
import io.reactivex.rxjava3.core.Flowable;
import java.time.Duration;
import java.util.Comparator;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BiFunction;
import org.jspecify.annotations.Nullable;
import org.junit.After;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Spans a workflow run emits, mirroring Python ADK's {@code test_node_tracing.py}. */
@RunWith(JUnit4.class)
public final class NodeTracingTest {

  private static final String APP = "app";
  private static final String USER = "user";
  private static final String SESSION_ID = "session";
  private static final Start START = Start.INSTANCE;
  private static final AttributeKey<String> OPERATION =
      AttributeKey.stringKey("gen_ai.operation.name");
  private static final AttributeKey<String> CONVERSATION_ID =
      AttributeKey.stringKey("gen_ai.conversation.id");
  private static final AttributeKey<List<String>> ASSOCIATED_EVENT_IDS =
      AttributeKey.stringArrayKey("gcp.vertex.agent.associated_event_ids");
  private static final AttributeKey<Boolean> NESTED =
      AttributeKey.booleanKey("gen_ai.workflow.nested");
  private static final AttributeKey<String> ERROR_TYPE = AttributeKey.stringKey("error.type");

  @Rule public final OpenTelemetryRule openTelemetryRule = OpenTelemetryRule.create();

  private Tracer originalTracer;

  @Before
  public void setUp() {
    originalTracer = Tracing.getTracer();
    Tracing.setTracerForTesting(openTelemetryRule.getOpenTelemetry().getTracer("test"));
  }

  @After
  public void tearDown() {
    Tracing.setTracerForTesting(originalTracer);
  }

  @Test
  public void run_workflowWithANode_nestsInvokeNodeUnderInvokeWorkflowUnderInvocation() {
    Session session = runAsApp(workflow(new Edge(START, emitter("greet", "hello"))));

    SpanData workflow = span("invoke_workflow wf");
    assertThat(workflow.getParentSpanId()).isEqualTo(span("invocation").getSpanId());
    assertThat(workflow.getAttributes().asMap())
        .containsExactly(
            OPERATION,
            "invoke_workflow",
            CONVERSATION_ID,
            SESSION_ID,
            AttributeKey.stringKey("gen_ai.workflow.name"),
            "wf");
    SpanData greet = span("invoke_node greet");
    assertThat(greet.getParentSpanId()).isEqualTo(workflow.getSpanId());
    assertThat(greet.getAttributes().get(OPERATION)).isEqualTo("invoke_node");
    assertThat(greet.getAttributes().get(CONVERSATION_ID)).isEqualTo(SESSION_ID);
    List<String> associated = greet.getAttributes().get(ASSOCIATED_EVENT_IDS);
    assertThat(associated).isNotEmpty();
    assertThat(eventIds(session)).containsAtLeastElementsIn(associated);
    // Each span ends no later than the span it nests under.
    assertThat(greet.getEndEpochNanos()).isAtMost(workflow.getEndEpochNanos());
    assertThat(workflow.getEndEpochNanos()).isAtMost(span("invocation").getEndEpochNanos());
  }

  @Test
  public void run_nestedWorkflow_flagsOnlyTheInnerWorkflowAsNested() {
    Workflow inner = workflow("inner", new Edge(START, emitter("step", "done")));

    runAsApp(workflow("outer", new Edge(START, inner)));

    SpanData outer = span("invoke_workflow outer");
    SpanData innerSpan = span("invoke_workflow inner");
    assertThat(outer.getAttributes().get(NESTED)).isNull();
    assertThat(innerSpan.getAttributes().get(NESTED)).isTrue();
    assertThat(innerSpan.getParentSpanId()).isEqualTo(outer.getSpanId());
    assertThat(span("invoke_node step").getParentSpanId()).isEqualTo(innerSpan.getSpanId());
  }

  @Test
  public void run_workflowStartedByANode_isNestedUnderThatNode() {
    Workflow inner = workflow("inner", new Edge(START, emitter("leaf", "done")));
    Node caller = dispatcher("caller", (ctx, input) -> ctx.runNode(inner).toFlowable());

    runAsApp(workflow("outer", new Edge(START, caller)));

    SpanData innerSpan = span("invoke_workflow inner");
    assertThat(innerSpan.getAttributes().get(NESTED)).isTrue();
    assertThat(innerSpan.getParentSpanId()).isEqualTo(span("invoke_node caller").getSpanId());
  }

  @Test
  public void run_workflowRootOfARunnerStartedByANode_isNested() {
    Runner innerRunner =
        runnerFor(workflow("inner", new Edge(START, emitter("leaf", "done"))), "inner");
    Node caller =
        new TestNode(
            "caller",
            (ctx, input) ->
                innerRunner.runAsync(USER, "inner", userMessage()).ignoreElements().toFlowable());

    runAsApp(workflow("outer", new Edge(START, caller)));

    assertThat(span("invoke_workflow outer").getAttributes().get(NESTED)).isNull();
    assertThat(span("invoke_workflow inner").getAttributes().get(NESTED)).isTrue();
  }

  @Test
  public void run_agentNode_opensOnlyItsOwnInvokeAgentSpan() {
    runAsApp(
        workflow(
            new Edge(
                START,
                createTestAgentBuilder(createTestLlm(createTextLlmResponse("hi")))
                    .name("helper")
                    .build())));

    assertThat(spanNames()).doesNotContain("invoke_node helper");
    assertThat(span("invoke_agent helper").getParentSpanId())
        .isEqualTo(span("invoke_workflow wf").getSpanId());
  }

  @Test
  public void run_agentNodeCallingATool_keepsEveryModelCallUnderItsAgent() {
    LlmAgent helper =
        createTestAgentBuilder(
                createTestLlm(
                    createFunctionCallLlmResponse("call_1", "echo_tool", ImmutableMap.of()),
                    createTextLlmResponse("done")))
            .name("helper")
            .tools(new EchoTool())
            .build();

    runAsApp(workflow(new Edge(START, helper)));

    String agentSpanId = span("invoke_agent helper").getSpanId();
    ImmutableList<SpanData> modelCalls = spansNamed("call_llm");
    assertThat(modelCalls.stream().map(SpanData::getParentSpanId))
        .containsExactly(agentSpanId, agentSpanId);
    // ADK Java runs a tool under the model call that asked for it.
    assertThat(span("execute_tool echo_tool").getParentSpanId())
        .isEqualTo(modelCalls.get(0).getSpanId());
  }

  @Test
  public void run_parallelItems_nestUnderTheParallelNode() {
    Node worker = new TestNode("worker", (ctx, item) -> Flowable.just("got " + item));
    Node items = emitter("items", ImmutableList.of(1, 2));

    runAsApp(
        workflow(new Edge(START, items), new Edge(items, ParallelWorkers.parallelNode(worker))));

    // The parallel node takes its worker's name, so its span and each item's share one name.
    String workflowSpanId = span("invoke_workflow wf").getSpanId();
    SpanData parallel =
        spansNamed("invoke_node worker").stream()
            .filter(s -> s.getParentSpanId().equals(workflowSpanId))
            .collect(onlyElement());
    assertThat(
            spansNamed("invoke_node worker").stream()
                .filter(s -> s.getParentSpanId().equals(parallel.getSpanId())))
        .hasSize(2);
  }

  @Test
  public void run_timedNodeRunningAChild_nestsTheChildUnderIt() {
    Node child = emitter("child", "c");
    Node caller =
        new TimedNode(
            "caller",
            Duration.ofSeconds(10),
            /* rerunOnResume= */ true,
            (ctx, input) -> ctx.runNode(child).ignoreElement().toFlowable());

    runAsApp(workflow(new Edge(START, caller)));

    assertThat(span("invoke_node child").getParentSpanId())
        .isEqualTo(span("invoke_node caller").getSpanId());
  }

  @Test
  public void run_sequentialAgentNode_nestsEverySubAgentUnderIt() {
    runAsApp(workflow(new Edge(START, sequential("seq", textAgent("a"), textAgent("b")))));

    assertThat(span("invoke_agent seq").getParentSpanId())
        .isEqualTo(span("invoke_workflow wf").getSpanId());
    assertAgentsUnder("seq", "a", "b");
  }

  @Test
  public void run_sequentialAgentNodeWhoseFirstSubAgentCallsATool_nestsBothUnderIt() {
    runAsApp(workflow(new Edge(START, sequential("seq", toolCallingAgent(), textAgent("b")))));

    assertAgentsUnder("seq", "helper", "b");
  }

  @Test
  public void run_appRootSequentialAgent_nestsEverySubAgentUnderIt() {
    Runner runner =
        Runner.builder()
            .app(
                App.builder()
                    .name(APP)
                    .rootAgent(sequential("seq", toolCallingAgent(), textAgent("b")))
                    .build())
            .build();
    var unused =
        runner.sessionService().createSession(new SessionKey(APP, USER, SESSION_ID)).blockingGet();
    runner
        .runAsync(USER, SESSION_ID, userMessage())
        .timeout(30, SECONDS)
        // A caller that waits on each event resumes the run on another thread.
        .concatMap(event -> Flowable.just(event).delay(1, TimeUnit.MILLISECONDS))
        .blockingSubscribe();
    awaitInvocationSpan();

    String traceId = span("invoke_agent seq").getTraceId();
    assertThat(openTelemetryRule.getSpans().stream().map(SpanData::getTraceId).distinct())
        .containsExactly(traceId);
    assertAgentsUnder("seq", "helper", "b");
  }

  @Test
  public void run_loopAgentNode_nestsEveryIterationUnderIt() {
    LoopAgent loop =
        LoopAgent.builder()
            .name("loop")
            .maxIterations(2)
            .subAgents(ImmutableList.of(textAgent("a"), textAgent("b")))
            .build();

    runAsApp(workflow(new Edge(START, loop)));

    assertThat(spansNamed("invoke_agent a")).hasSize(2);
    assertAgentsUnder("loop", "a", "b");
  }

  /**
   * Asserts that every {@code invoke_agent} span of {@code children} nests under {@code parent}.
   */
  private void assertAgentsUnder(String parent, String... children) {
    String parentId = span("invoke_agent " + parent).getSpanId();
    for (String child : children) {
      assertWithMessage(child)
          .that(spansNamed("invoke_agent " + child).stream().map(SpanData::getParentSpanId))
          .containsNoneOf("", "0000000000000000");
      assertWithMessage(child)
          .that(
              spansNamed("invoke_agent " + child).stream()
                  .map(SpanData::getParentSpanId)
                  .distinct())
          .containsExactly(parentId);
    }
  }

  private static SequentialAgent sequential(String name, BaseAgent... subAgents) {
    return SequentialAgent.builder().name(name).subAgents(ImmutableList.copyOf(subAgents)).build();
  }

  private static LlmAgent textAgent(String name) {
    return createTestAgentBuilder(createTestLlm(createTextLlmResponse("ok"))).name(name).build();
  }

  /** An agent named {@code helper} whose model calls {@code echo_tool}, then answers. */
  private static LlmAgent toolCallingAgent() {
    return createTestAgentBuilder(
            createTestLlm(
                createFunctionCallLlmResponse("call_1", "echo_tool", ImmutableMap.of()),
                createTextLlmResponse("done")))
        .name("helper")
        .tools(new EchoTool())
        .build();
  }

  @Test
  public void run_fannedOutAndDynamicChildren_nestUnderTheirCaller() {
    // Branches without output, since a workflow allows only one terminal output.
    Node left = TestNode.of("left");
    Node right = TestNode.of("right");
    Node child = emitter("child", "c");
    Node caller =
        dispatcher("caller", (ctx, input) -> ctx.runNode(child).ignoreElement().toFlowable());

    runAsApp(workflow(new Edge(START, left), new Edge(START, right), new Edge(START, caller)));

    String workflowSpanId = span("invoke_workflow wf").getSpanId();
    assertThat(span("invoke_node left").getParentSpanId()).isEqualTo(workflowSpanId);
    assertThat(span("invoke_node right").getParentSpanId()).isEqualTo(workflowSpanId);
    assertThat(span("invoke_node child").getParentSpanId())
        .isEqualTo(span("invoke_node caller").getSpanId());
  }

  @Test
  public void run_retriedNode_getsASpanPerAttemptAndTheFailedOneRecordsTheError() {
    AtomicInteger calls = new AtomicInteger();
    Node flaky =
        new RetriedNode(
            "flaky",
            (ctx, input) ->
                calls.incrementAndGet() == 1
                    ? Flowable.error(new TestNodeException("first try"))
                    : Flowable.just("ok"));

    runAsApp(workflow(new Edge(START, flaky)));

    ImmutableList<SpanData> attempts = spansNamed("invoke_node flaky");
    assertThat(attempts).hasSize(2);
    assertThat(attempts.get(0).getAttributes().get(ERROR_TYPE)).isEqualTo("TestNodeException");
    assertThat(attempts.get(0).getEvents().stream().map(e -> e.getName())).contains("exception");
    assertThat(attempts.get(0).getStatus().getStatusCode()).isEqualTo(StatusCode.ERROR);
    assertThat(attempts.get(0).getStatus().getDescription())
        .isEqualTo("TestNodeException: first try");
    assertThat(attempts.get(1).getAttributes().get(ERROR_TYPE)).isNull();
    assertThat(attempts.get(1).getStatus().getStatusCode()).isEqualTo(StatusCode.UNSET);
    // A retry starts on another thread, and still nests under the workflow.
    String workflowSpanId = span("invoke_workflow wf").getSpanId();
    assertThat(attempts.stream().map(SpanData::getParentSpanId))
        .containsExactly(workflowSpanId, workflowSpanId);
  }

  @Test
  public void run_failedNodeAttempt_listsNoAssociatedEvents() {
    AtomicInteger calls = new AtomicInteger();
    Node flaky =
        new RetriedNode(
            "flaky",
            (ctx, input) -> {
              int call = calls.incrementAndGet();
              Flowable<Object> message = Flowable.just(textEvent("attempt " + call));
              return call == 1
                  ? message.concatWith(Flowable.error(new TestNodeException("first try")))
                  : message.concatWith(Flowable.just("ok"));
            });

    Session session = runAsApp(workflow(new Edge(START, flaky)));

    ImmutableList<SpanData> attempts = spansNamed("invoke_node flaky");
    assertThat(attempts.get(0).getAttributes().get(ERROR_TYPE)).isEqualTo("TestNodeException");
    assertThat(attempts.get(0).getAttributes().get(ASSOCIATED_EVENT_IDS)).isNull();
    assertThat(attempts.get(1).getAttributes().get(ASSOCIATED_EVENT_IDS))
        .contains(eventWithText(session, "attempt 2").id());
    assertThat(attempts.get(1).getAttributes().get(ASSOCIATED_EVENT_IDS))
        .doesNotContain(eventWithText(session, "attempt 1").id());
  }

  @Test
  public void run_nodeEmittingAnEventWithoutAnId_succeeds() {
    Node anonymous =
        new TestNode(
            "anonymous",
            (ctx, input) ->
                Flowable.just(
                    Event.builder()
                        .author("")
                        .content(Content.builder().role("model").parts(Part.fromText("hi")).build())
                        .build()));

    runAsApp(workflow(new Edge(START, anonymous)));

    assertThat(span("invoke_node anonymous").getStatus().getStatusCode())
        .isEqualTo(StatusCode.UNSET);
  }

  @Test
  public void run_nodeWhoseChildPauses_listsItsEvents() {
    Node ask =
        new TestNode(
            "ask",
            (ctx, input) ->
                Flowable.just(
                    RequestInput.builder().interruptId("ask_1").message("name?").build()));
    Node caller =
        dispatcher(
            "caller",
            (ctx, input) ->
                Flowable.<Object>just(textEvent("before the child"))
                    .concatWith(ctx.runNode(ask).toFlowable()));

    Session session = runAsApp(workflow(new Edge(START, caller)));

    assertThat(span("invoke_node caller").getAttributes().get(ASSOCIATED_EVENT_IDS))
        .contains(eventWithText(session, "before the child").id());
  }

  @Test
  public void run_childFailure_marksEveryEnclosingWorkflowSpan() {
    Workflow inner =
        workflow("inner", new Edge(START, throwing("boom", new TestNodeException("boom"))));

    runFailingAsApp(workflow("outer", new Edge(START, inner)), TestNodeException.class);

    for (String name :
        ImmutableList.of("invoke_node boom", "invoke_workflow inner", "invoke_workflow outer")) {
      assertWithMessage(name)
          .that(span(name).getAttributes().get(ERROR_TYPE))
          .isEqualTo("TestNodeException");
      assertWithMessage(name)
          .that(span(name).getStatus().getStatusCode())
          .isEqualTo(StatusCode.ERROR);
    }
    assertThat(span("invoke_node boom").getStatus().getDescription())
        .isEqualTo("TestNodeException: boom");
    // A nested workflow gets its child's failure back as data, which Python describes by message.
    assertThat(span("invoke_workflow inner").getStatus().getDescription()).isEqualTo("boom");
    assertThat(span("invoke_workflow outer").getStatus().getDescription())
        .isEqualTo("TestNodeException: boom");
  }

  @Test
  public void run_retriedRootWorkflow_keepsOneSpanAcrossItsAttempts() {
    AtomicInteger calls = new AtomicInteger();
    Node flaky =
        new TestNode(
            "flaky",
            (ctx, input) ->
                calls.incrementAndGet() == 1
                    ? Flowable.error(new TestNodeException("first try"))
                    : Flowable.just("ok"));
    Workflow wf =
        Workflow.builder()
            .name("wf")
            .edges(new Edge(START, flaky))
            .config(NodeConfig.builder().retryConfig(instantRetry(2)).build())
            .build();

    runAsApp(wf);

    assertThat(spansNamed("invoke_workflow wf")).hasSize(1);
    assertThat(spansNamed("invoke_node flaky")).hasSize(2);
    assertThat(span("invoke_workflow wf").getAttributes().get(ERROR_TYPE)).isNull();
  }

  @Test
  public void run_nodeAskingForInput_pausesWithoutAnErrorAndListsTheRequestEvent() {
    Node ask =
        new TestNode(
            "ask",
            (ctx, input) ->
                Flowable.just(
                    RequestInput.builder().interruptId("ask_1").message("name?").build()));

    Session session = runAsApp(workflow(new Edge(START, ask)));

    SpanData askSpan = span("invoke_node ask");
    assertThat(askSpan.getAttributes().get(ERROR_TYPE)).isNull();
    Event request =
        session.immutableEvents().stream()
            .filter(e -> e.longRunningToolIds().orElse(ImmutableSet.of()).contains("ask_1"))
            .collect(onlyElement());
    assertThat(askSpan.getAttributes().get(ASSOCIATED_EVENT_IDS)).contains(request.id());
  }

  @Test
  public void run_functionNodeAskingForInput_listsTheRequestEventOnItsSpan() {
    Node ask =
        FunctionNodes.of(
            "ask",
            Object.class,
            String.class,
            (ctx, input) -> FunctionNodes.requestInput("ask_1", "name?"));

    Session session = runAsApp(workflow(new Edge(START, ask)));

    SpanData askSpan = span("invoke_node ask");
    assertThat(askSpan.getAttributes().get(ERROR_TYPE)).isNull();
    Event request =
        session.immutableEvents().stream()
            .filter(e -> e.longRunningToolIds().orElse(ImmutableSet.of()).contains("ask_1"))
            .collect(onlyElement());
    assertThat(askSpan.getAttributes().get(ASSOCIATED_EVENT_IDS)).contains(request.id());
  }

  @Test
  public void run_timedOutNode_recordsNodeTimeoutException() {
    Node slow =
        new TimedNode(
            "slow",
            Duration.ofMillis(50),
            /* rerunOnResume= */ false,
            (ctx, input) ->
                Flowable.<Object>just(textEvent("started")).concatWith(Flowable.never()));

    runFailingAsApp(workflow(new Edge(START, slow)), NodeTimeoutException.class);

    SpanData slowSpan = span("invoke_node slow");
    assertThat(slowSpan.getAttributes().get(ERROR_TYPE)).isEqualTo("NodeTimeoutException");
    assertThat(slowSpan.getAttributes().get(ASSOCIATED_EVENT_IDS)).isNull();
  }

  @Test
  public void run_nodeCanceledByAFailingSibling_isNotMarkedFailed() {
    Node waiter =
        new TestNode(
            "waiter",
            (ctx, input) ->
                Flowable.<Object>just(textEvent("waiting")).concatWith(Flowable.never()));
    Node boom =
        new TestNode(
            "boom",
            (ctx, input) ->
                Flowable.timer(50, TimeUnit.MILLISECONDS)
                    .flatMap(unused -> Flowable.error(new TestNodeException("boom"))));

    runFailingAsApp(
        workflow(new Edge(START, waiter), new Edge(START, boom)), TestNodeException.class);

    SpanData waiterSpan = span("invoke_node waiter");
    assertThat(waiterSpan.getAttributes().get(ERROR_TYPE)).isNull();
    assertThat(waiterSpan.getStatus().getStatusCode()).isEqualTo(StatusCode.UNSET);
    assertThat(waiterSpan.getAttributes().get(ASSOCIATED_EVENT_IDS)).isNull();
  }

  @Test
  public void run_rootPlainNode_opensInvokeNodeUnderInvocation() {
    runAsApp(emitter("solo", "alone"));

    assertThat(span("invoke_node solo").getParentSpanId())
        .isEqualTo(span("invocation").getSpanId());
  }

  /** Runs {@code root} as an app's root node and returns the session it left. */
  @CanIgnoreReturnValue
  private Session runAsApp(Node root) {
    Runner runner = runnerFor(root, SESSION_ID);
    runner.runAsync(USER, SESSION_ID, userMessage()).timeout(30, SECONDS).blockingSubscribe();
    awaitInvocationSpan();
    return storedSession(runner);
  }

  /** Runs {@code root} as an app's root node for a turn that must fail with {@code expected}. */
  private void runFailingAsApp(Node root, Class<? extends Throwable> expected) {
    Runner runner = runnerFor(root, SESSION_ID);
    runner
        .runAsync(USER, SESSION_ID, userMessage())
        .timeout(30, SECONDS)
        .test()
        .awaitDone(30, SECONDS)
        .assertError(expected::isInstance);
    awaitInvocationSpan();
  }

  /** Waits for the {@code invocation} span, which ends after the caller gets the run's end. */
  private void awaitInvocationSpan() {
    for (int i = 0; i < 100 && spansNamed("invocation").isEmpty(); i++) {
      try {
        Thread.sleep(10);
      } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
        throw new AssertionError(e);
      }
    }
  }

  private static Runner runnerFor(Node root, String sessionId) {
    Runner runner = Runner.builder().app(App.builder().name(APP).rootNode(root).build()).build();
    var unused =
        runner.sessionService().createSession(new SessionKey(APP, USER, sessionId)).blockingGet();
    return runner;
  }

  private static Session storedSession(Runner runner) {
    return runner
        .sessionService()
        .getSession(APP, USER, SESSION_ID, Optional.empty())
        .blockingGet();
  }

  private static ImmutableList<String> eventIds(Session session) {
    return session.immutableEvents().stream().map(Event::id).collect(toImmutableList());
  }

  private static Event eventWithText(Session session, String text) {
    return session.immutableEvents().stream()
        .filter(e ->
            e.content()
                .flatMap(c -> c.parts().flatMap(parts -> parts.stream().findFirst()))
                .flatMap(Part::text)
                .map(text::equals)
                .orElse(false))
        .collect(onlyElement());
  }

  private static Content userMessage() {
    return Content.builder().role("user").parts(Part.fromText("go")).build();
  }

  private static Event textEvent(String text) {
    return Event.builder()
        .id(Event.generateEventId())
        .author("")
        .content(Content.builder().role("model").parts(Part.fromText(text)).build())
        .build();
  }

  private static RetryConfig instantRetry(int maxAttempts) {
    return RetryConfig.builder()
        .maxAttempts(maxAttempts)
        .initialDelay(Duration.ZERO)
        .jitter(0)
        .build();
  }

  /** Returns the ended spans named {@code name}, oldest first. */
  private ImmutableList<SpanData> spansNamed(String name) {
    return openTelemetryRule.getSpans().stream()
        .filter(s -> s.getName().equals(name))
        .sorted(Comparator.comparingLong(SpanData::getStartEpochNanos))
        .collect(toImmutableList());
  }

  private SpanData span(String name) {
    return spansNamed(name).stream().collect(onlyElement());
  }

  private ImmutableList<String> spanNames() {
    return openTelemetryRule.getSpans().stream().map(SpanData::getName).collect(toImmutableList());
  }

  /** A node failure a test raises on purpose. */
  private static final class TestNodeException extends RuntimeException {
    TestNodeException(String message) {
      super(message);
    }
  }

  /** A node retried once, at once, after it fails. */
  private record RetriedNode(String name, BiFunction<Context, @Nullable Object, Flowable<?>> body)
      implements Node {
    @Override
    public NodeConfig config() {
      return NodeConfig.builder().retryConfig(instantRetry(2)).build();
    }

    @Override
    public Flowable<?> runNode(Context context, @Nullable Object nodeInput) {
      return body.apply(context, nodeInput);
    }
  }

  /** A node whose attempts time out after {@code timeout}. */
  private record TimedNode(
      String name,
      Duration timeout,
      boolean rerunOnResume,
      BiFunction<Context, @Nullable Object, Flowable<?>> body)
      implements Node {
    @Override
    public NodeConfig config() {
      return NodeConfig.builder().timeout(timeout).build();
    }

    @Override
    public Flowable<?> runNode(Context context, @Nullable Object nodeInput) {
      return body.apply(context, nodeInput);
    }
  }
}
