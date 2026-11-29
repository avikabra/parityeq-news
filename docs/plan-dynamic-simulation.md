# Plan — From Static Reranking to a Dynamic LLM-Agent Experiment

Group 2: Avi Kabra, Snikitha Banda, Thomas Papavramidis.
Direction set by Nikita's feedback on the midterm. Architecture:
`docs/architecture.md`.

## The one-sentence version

We keep the stored article pools and our ranking policies, and we build the
experiment the midterm could not run: simulated readers whose knowledge
changes over rounds, scored by a panel of independent AI evaluators, exposed
to different ranking policies, so we can measure what each policy does to
readers over time.

## Decisions (Step 0, decided 2026-11-09 by Avi)

1. Outcomes: factual knowledge and event interpretation are primary.
   Expressed political opinion is NOT a backup measure: the group wants to
   know whether political opinions are conveyed and moved by the ranking
   policies, so opinion is measured as a real outcome across all three
   policies. Because direct self-placement questions are unreliable with
   LLMs (Nikita point 10), opinion is inferred indirectly (see Phase 6).
2. Policies compared, three only: our J reranker (swap repair);
   utility-only ranking; baseline = newest-first.
3. Models and budget (hard constraint, decided 2026-11-09): NO paid API
   access, NO cluster access, and NOT on Avi's laptop. Models run locally
   on Link's VM (CPU-only, limited shared memory): small open-weight
   models only (roughly 1-3B parameters, quantized), run one at a time.
   The evaluator panel is three independent small model families (e.g.
   Llama, Qwen, Gemma class). This caps the scale (agents x rounds x
   articles scored), makes caching mandatory, and requires every run to
   be resumable from the cache. The inference layer is config-based so
   models can be swapped without code changes. Panel quality is validated
   against AllSides labels before use; small models are a stated
   limitation of the design.
4. Knowledge state representation: a reader's state is the set of claims
   they have already encountered (from the existing claim groups), a short
   written summary of what they currently believe, and a confidence level
   for each belief. Beliefs and confidence are both tracked and updated
   across rounds. Everything else in the design reads or writes this
   object.

## Phase 1 — Literature review and the novelty statement (parallel track)

- Survey: fairness/diversity-aware ranking, DPP-based diversification,
  LLM-agent social simulation, LLM-as-judge evaluation, recommender-system
  user simulation.
- Output: one page. What is established, what is not, and our contribution
  stated in one paragraph plus a 30-second spoken version.
- This phase gates the final report's contribution section, not the build.

## Phase 2 — Send the design out for feedback (immediate, then ongoing)

- Send `docs/architecture.md` plus the research question to Nikita and the
  TA now, before implementation. (Nikita point 13.)
- One iteration round on actors, flows, and assumptions is expected and
  planned for, not treated as a delay.

## Phase 3 — Evaluator panel (first build)

- One module: input is an article plus a reader's current state; output per
  model is scores for relevance, new information for this reader, framing,
  and lean; the module aggregates across models and records disagreement.
- Every call is cached to disk (article x state x model), so reruns are
  cheap and experiments are reproducible.
- Validation before use: on a sample of Window A articles, compare panel
  lean scores against AllSides outlet labels and against the old TF-IDF
  classifier. Report agreement and disagreement honestly; agreement is not
  neutrality.
- Replaces: the TF-IDF lean classifier and the word-list scoring as the
  primary measurement. The classifier stays in the repo as a baseline.

## Phase 4 — Reader agents and knowledge state

- Reader agent: a profile (topic interests, starting knowledge, starting
  interpretation of the active events) plus the knowledge state from
  Decision 4.
- Reading step: the agent reads its feed for the round and produces an
  updated state (new claims learned, claims repeated, interpretation
  notes). The update is written by the model but stored as structured data.
- Guard against the known failure mode: persona prompts collapsing into
  stereotypes. Keep personas factual and thin (interests, prior knowledge,
  habits), not demographic caricatures, and check early outputs for it.

## Phase 5 — The simulation loop

- Round = one day of pool. Per round, per reader: evaluators score the
  candidate articles against the reader's state; the active policy ranks;
  the reader reads the top of the feed; the state updates; everything is
  logged (scores, feed, state diff).
- Utility becomes state-dependent here: an article's value drops as its
  claims enter the reader's seen set. The existing utility formula is the
  starting point, with the novelty term added.
- The existing pipeline already does pool -> score -> rank for one pass;
  this phase wraps it in the round loop and swaps in the panel scores and
  state-dependent utility.

## Phase 6 — Outcome measurement

- Probe sets, written once and frozen: factual knowledge questions about
  the window's events; interpretation prompts (summarise what happened and
  why it matters); indirect opinion questions (no direct left/right
  self-placement).
- Wording sensitivity test: each probe in at least two phrasings. A result
  that flips with phrasing is reported as a measurement artifact, not a
  belief change. (Nikita point 10.)
- Measurement schedule: before round 1, then at fixed intervals, then at
  the end. Same probes every time.

## Phase 7 — Experiments

- Pilot first: a handful of reader agents, a few rounds, one policy. Goal
  is to catch nonsense cheaply (agents not updating, evaluators flat,
  probes unstable).
- Main run: matched reader agents cloned across the three policies, same
  pools, same starting states. Compare trajectories: knowledge gained,
  interpretation distance between policy groups over rounds, opinion
  movement as secondary.
- Report worst case as well as average, as in the midterm.

## Phase 8 — Deliverables

- Final report following the course template: novelty statement,
  architecture, experimental results, limitations.
- Presentation as a separate deliverable telling the same story.
- Limitations stated plainly: simulated readers are not people, evaluator
  agreement is not neutrality, results are conditional on probe wording,
  and the external world is acknowledged but not simulated.

## Suggested split

- Evaluator panel and caching: one person.
- Reader agents and knowledge state: one person.
- Loop, policies, and experiment runner: one person.
- Literature review and measurement probes: shared, started immediately
  because both gate other work.

## Order of work

Decisions -> design out for feedback -> literature review (parallel) ->
evaluator panel -> reader agents -> loop -> measurement -> pilot -> main
run -> report and presentation.
