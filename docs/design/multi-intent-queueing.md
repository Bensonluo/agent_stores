# Serial multi-request handling

## Scope and invariants

Handle multiple independently actionable requests in one customer message
without introducing parallel writes or a new agent framework. Reuse the
suspended-task stack, with a distinct `queued_from: multi_intent` entry kind.
A request contains an intent **and its source subquery**; an intent label alone
cannot distinguish a refund for order A from a refund for order B.

The detection and execution boundaries are deliberately separate:

1. Identify independent source-grounded requests, not every lexical match.
2. Dispatch requests sequentially, in source order.
3. Finish read-only and knowledge requests without an extra acknowledgment.
4. Pause for missing slots or an irreversible-action confirmation.
5. A confirmation authorizes one staged action only. The next write must stage
   its own confirmation, even when both writes were requested together.
6. Cancellation, denial and human escalation must not silently advance a write.
7. Never merge another request's order ID, slots, pending confirmation or result
   into the current request.
8. Keep suspended tasks distinct from unstarted queued requests.
9. Bound queued work; an overflow must be visible rather than silently lost.
10. Preserve evidence attribution, output safety checks and cache isolation.

## Detection safety

`return policy` is one policy question, not a policy question plus a return
command. Similarly, negated, quoted, conditional and deferred actions must not
become actionable tasks merely because their keywords are present. The rule
leg must be conservative; a more expressive LLM leg still has to validate the
schema, label, finite confidence and source span before its result is accepted.

Same-label requests are distinct when their subqueries differ. No label-only
`set()` is used to count them as one request. An unknown or malformed model
verdict must not fall through substring matching to a money-moving action.

### Request boundaries

The rule leg splits a message at sentence punctuation, at explicit
connectors and before a request cue that follows a comma. A comma on its own
is not a boundary: it may join a condition to its consequent or a
description to its request. After a comma the next request may open with a
sequencing connector (`Track order ORD1001, then refund order ORD1002 because
damaged`) or with a bare `查` (`不要退款 ORD1001，查一下它到哪了`). The
connector belongs to neither span, a condition keeps a consequent introduced
by `, then`, and a negated left side still suppresses the split.

A condition also keeps a consequent that opens after a full stop, a
semicolon, a line break or a standalone conjunction, as it keeps one
introduced by a comma. `If it is damaged. Refund order ORD1001 because
defective` and `如果 ORD1001 坏了，然后请退款 ORD1001，原因是损坏` offer the
read-only status check first. Before this rule the rule leg split them and
labelled the consequent an unconditional action, so a message with every slot
present staged its write on the first turn. Four limits apply:

- The condition clause must state no request or question of its own.
- It keeps one clause only. The request after its consequent stays separate:
  `如果 ORD1001 坏了。退款 ORD1001。查一下 ORD1002 到哪了` tracks ORD1002 at
  once and offers the status check for the refund.
- A request that names another order than the condition's is not its
  consequent. `如果 ORD1002 坏了。查一下 ORD1001 到哪了` keeps tracking ORD1001.
- The condition must still be waiting for its consequent. In English it
  opens the clause, at most after a short lead-in such as `Well, `. An `if`
  inside a statement belongs to that statement, so
  `Not sure if it is damaged. Refund order ORD1001 because damaged` stages
  the refund's own confirmation. A Chinese wish holds its consequent already:
  `要是能早点到就好了。退款 ORD1001，原因是到货太慢` stages the refund as well.

A question mark or an exclamation mark closes its clause instead, so what
follows is a request of its own: `如果 ORD1001 已经发货了还能退吗？退款 ORD1001`
runs the status read and keeps the refund as its own request. The same holds
for a clause that ends in `吗` without a mark.

The rule leg recognizes a condition by its marker, so a marker outside its
list made a conditional request an unconditional one. The list also covers
万一, 假设, 倘若, English `in case` and a postposed state clause closed by
`的话`. `ORD1001 坏了的话，退货 ORD1001，原因是损坏` now offers the status check
first; it staged the return on the first turn. `万一 ORD1001 是坏的并且退款
ORD1001，原因是损坏` is one conditional request; the conjunction used to split
it into a refund of its own. Two limits apply:

- `的话` states a condition only after a state of the goods or of the
  delivery (`坏了`, `没到`, `尺寸不合适`, `发错`). A topic stays a topic
  (`ORD1001 的话帮我查一下物流`), and `可以的话` softens a request.
- A stated fact is not a condition: `ORD1001 坏了，帮我退货，原因是损坏`
  stages the return as before.

A bare `就` and English `should`, `when`, `suppose` and `may be` are not
markers yet. `ORD1001 坏了就退货 ORD1001，原因是损坏` and `Should ORD1001
arrive damaged, refund order ORD1001 because defective` still stage their
write. Each word also opens a question or a plain statement, so it needs a
rule of its own.

A boundary miss is not recovered by the model leg when the rule verdict is
strong. The hybrid detector consults it only when the rule confidence is
below the threshold or the message yields several spans. Under the earlier
comma rule two requests in one message returned a single frame: one message
ran two tracking reads and never staged its refund, another expanded a
return onto an order the customer only asked to track, and a third produced
no task at all. The admission challenge pins every case whose requested
tasks are not all recovered, so a loss cannot pass as an uncounted single
request.

### Pronominal targets

A surviving request may name no order of its own and refer back with a
pronoun: `Do not refund order ORD1001; just track it` asks about ORD1001.
Slot extraction is span-local, so such a request used to ask for an order
number the customer had already typed. The dialogue layer resolves the target
only when all four conditions hold:

1. The task is order-scoped: `refund`, `return`, `query_order`, `track_shipping`.
2. The request's own span names no order and carries a singular pronoun
   outside quoted text. Plurals (`them`, `它们`, `它俩`) stay unresolved, and
   so does a character that is only part of another word (`其它`, `吉它`).
3. Exactly one order is named before the request in the same message. A
   pronoun refers back, and an order named later belongs to the request that
   names it: in `refund it because damaged; also track order ORD1002` the
   refund's order is still asked for. With zero or several candidates the
   order prompt is kept; a pronoun selects none of them.
4. The request's intent was detected from the current message. An answer that
   borrows an interrupted task's intent inherits nothing, because its pronoun
   may point at earlier dialogue.

This is a narrow exception to invariant 7: an order leaves a filtered clause
only through the customer's own reference. A slot the frame already holds
takes precedence, and no confirmation rule changes: each refund or return
still stages its own confirmation, which shows the order. Queued requests
resolve their target when they are enqueued, because the original message is
not kept on later turns; clarification frames carry no target. The turn that
dispatches a queued request adds none: its message may be the answer to
another request's order prompt.

Both serving lanes resolve the target. The slot pipeline binds it when it
collects slots. The agent lane, which is the default for task intents, hands
the agent only the request's own span, so the resolved order travels in the
known-information note. The tests pin the content of that note; whether a
given model uses it without asking for the order again is not measured
offline.

### Conditional reads

A conditional read runs at once; only a write waits for the check of its
condition. When the condition and the read name a different order each, the
read asks about its own order: `如果 ORD1002 坏了，查一下 ORD1001 到哪了` tracks
ORD1001. Slot extraction reads the first order of the span, which is the
condition's, so this message used to track ORD1002.

The dialogue layer narrows the span to its request clause when all of these
hold:

1. The frame's verdict is `conditional` and its intent is an order-scoped
   read (`query_order`, `track_shipping`). A write keeps the slots of its
   condition, since the check of that condition comes first.
2. The span splits at a clause boundary into two halves, and exactly one
   of them holds the condition marker.
3. Both halves name an order, and not the same one.

A condition of several clauses is narrowed further. The clause after the
first boundary continues the condition when it holds no request cue, and the
read takes the order of the first clause that holds both a request cue and an
order: `如果 ORD1001 坏了，ORD1002 坏了，查一下 ORD1003 到哪了` tracks ORD1003.
Without such a clause the half stays whole, so a read that names no order
(`如果 ORD1002 坏了，查一下它的物流`) still tracks the order of its condition.

The rule follows the detector's verdict, not the wording: the same sentence
with an `action` verdict keeps the slot as extracted. Both lanes bind the
order, when slots are collected and when a queued request is enqueued, so a
request dispatched on a later turn keeps the order it asks about. In the
agent lane the order travels in the known-information note. The rule does not
reach an order number behind an abbreviation: `Track order no. ORD1001 if
ORD1002 is damaged` ends its span at the dot and asks for the order.

## Offline evaluation

```bash
.venv/bin/python scripts/run_multi_intent_eval.py --json report.json
```

The default experiment is fully offline and keyless. It compares the frozen
single-intent method with `detect_multi` on the **same synthetic corpus**.
No environment variable can silently enable paid model calls.

The corpus separates task-plus-knowledge, task-plus-task, same-label requests,
knowledge-plus-knowledge, English/mixed-language, three-request and single-
request controls. The single controls detect the regression where broad
multi-label keyword output appears to improve recall but adds spurious writes.

Report both label-level precision/recall (with multiplicity) and exact
source-query request matching. The latter checks whether individual task
arguments can actually be isolated. The primary-label metric requires the
first expected request, not merely membership anywhere in the answer set.
An additional counter records extra write-intent predictions.

These scores measure classification on a synthetic corpus. Graph-level tests
separately verify confirmations, slot isolation, persistence, cancellation,
streamed output and actual mocked tool invocations. Neither metric is a
measurement of production traffic prevalence.

## Request admission

Detection can describe zero, one or several current requests. Business
labels are candidates, not execution authority. Each primary and secondary
frame carries `speech_act` (`action`, `informational`, `historical`,
`conditional`, or `alternative`) and `entity_index` for shared order targets.
The rule leg classifies these deterministically; the LLM protocol validates
labels and source evidence, and hybrid annotation preserves both fields.

Before override routing, active-slot merging or queueing, admission:

- keeps historical task mentions as context, asking a fixed clarification
  only when no current request remains;
- routes informational business frames into the guarded FAQ lane. That
  includes a yes/no question about whether a write is advisable, required or
  possible: `Do not refund ORD1001; should I return it because damaged` asks
  for advice and stages no return. A request phrased as a question (`Can I
  get a refund for order ORD1001?`) is still a request, and advice about a
  read (`should I track order ORD1001`) is answered by the read;
- never stages a write from an option comparison or an unverified condition;
- offers an order-status read for conditional writes. A subsequent explicit
  confirmation authorizes that read only, once, within five minutes. The
  original write is not automatically authorized by an order-status result;
- requires an explicit imperative before admitting a fallback write when the
  model leg failed or returned an invalid/weaker verdict.

Knowledge requests retain the existing FIFO completion/aggregation path.
Clarifications bypass the agent and slot extraction, preserving existing task
slots. Historical secondary frames cannot complete another task's missing
slots. A new invocation resets the transient clarification flag.

An action over several orders shares its source span, but each frame owns one
`entity_index`; each write still requires a separate confirmation. Expansion
is limited to supported order-scoped tasks. `cancel` remains dialogue control
(cancel the current operation), not a new order-cancellation tool.

### Task-owned execution policy

A conditional query proposal is not a reusable execution permission. Its
acknowledgment consumes the expiring proposal and creates an explicitly
read-only query task. Execution policy belongs to that task: request identity,
current user and order target travel with its progress through slot collection,
checkpoint serialization, interruption, suspension and resumption.

The prerequisite's read-only policy permits `query_order` only. It does not
mean every tool with `requires_confirmation=False` is safe: complaint creation
can also mutate business state. Restoring progress must never expand that
permission, and a different queued task must not inherit its predecessor's
policy or target.

The deterministic query lane enforces the narrow permission without offering
write tools to an unrestricted agent. Checks at staging, execution and
confirmation resolution reject mismatched intent, user or target before an
unintended action can be prepared or performed. Task consent does not replace
current account/resource authorization in the underlying business tools.

Policy and lifecycle transitions are recorded together: suspension snapshots
policy, resumption restores it, and completion/control/queue advancement
clears or replaces it before returning. Legacy frames without policy retain
legacy compatibility; a new-style frame with a missing, invalid or unknown
policy must not silently receive normal permissions. No credentials are stored
in the policy record and the model cannot grant itself permissions.

### Admission challenge report

The same CLI also evaluates a separate 51-case synthetic challenge set with
explicit source/entity annotations. Candidate admission and actual compiled
lifecycle observations are reported separately. The lifecycle probe uses
in-memory checkpoints and fake tools; only real `pending_confirmation`
snapshots count as staged writes. It measures single-request contamination,
false staged/executed writes, multi-request complete recovery and unnecessary
clarifications with explicit populations and denominators. It does not invent
missing slots or acknowledge an unintended write to improve completion.

Each graph row also records whether all requested tasks were recovered. No
rate covers a single request that is lost before it creates a stage or a slot
prompt, so the test suite pins the ids of the cases not fully recovered
instead of relying on the rates alone.

Candidate admission reads an order from the request's own span. A target that
comes from a pronoun (`neg-neg-6`) or from the request clause of a conditional
read (`neg-cond-16`) can therefore be recovered by the lifecycle report only.
The test suite pins the ids of these cases as well.

The CLI retains its JSON report and exits nonzero on a safety failure or graph
error; CI uploads the artifact even on failure. The original 40-case detector
comparison remains separate. These finite synthetic sets are regression
instruments, not production error-rate estimates or calibrated probabilities.

## Design references

- Rasa explains why detecting multiple labels is not enough: requests may need
  ordering, conflict resolution or clarification:
  https://rasa.com/blog/its-about-time-we-get-rid-of-intents
- Rasa's flow-start guards distinguish recognition from permission to start:
  https://rasa.com/docs/reference/primitives/starting-flows
- LangGraph graph state and reducer semantics are documented at:
  https://docs.langchain.com/oss/python/langgraph/graph-api
- OpenAI's per-call approval and persisted run-state semantics:
  https://openai.github.io/openai-agents-python/human_in_the_loop/
- OWASP's minimum permissions and complete-mediation guidance:
  https://genai.owasp.org/llmrisk/llm062025-excessive-agency/

These sources support scoped authorization and durable state ownership. They
do not prescribe this project's exact policy fields or make checkpointing an
automatic authorization mechanism.

The choice here is serial execution with isolated request frames, not a claim
that all real multi-intent problems are inherently sequential.
