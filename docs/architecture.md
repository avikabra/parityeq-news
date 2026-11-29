# Architecture — Dynamic Simulation Design (draft for feedback)

Status: draft conceptual design, following Nikita's feedback on the midterm.
Simple and conceptual on purpose. Share with Nikita and the TA before
implementation.

## Diagram

```
                         POLICYMAKERS
              (set rules for platforms: diversity duties,
               transparency, what must be disclosed)
                              |
                              | rules constrain the policy
                              v
  PUBLISHERS                                    RECOMMENDATION PLATFORM
  (news outlets: choose stories,        +--------------------------------------+
   framing, headlines, timing)          |                                      |
        |                               |   ARTICLE POOL                       |
        | articles                      |   (everything published that day;    |
        +------------------------------>|    our stored GDELT pools)           |
                                        |        |                             |
                                        |        v                             |
                                        |   EVALUATOR PANEL                    |
  EXTERNAL WORLD                        |   (several independent LLMs, e.g.    |
  (TV, social media, friends:           |    GPT + Claude + Gemini; each sees  |
   readers learn from these too;        |    the article AND the reader's      |
   we acknowledge them,                 |    current knowledge state; scores   |
   we do NOT simulate them)             |    relevance, new information,       |
        |                               |    framing, lean)                    |
        | background knowledge          |        |                             |
        |                               |        v                             |
        v                               |   RANKING POLICY  <<< OUR ALGORITHM  |
  READER AGENTS                         |   (picks the next articles; we       |
  (LLM readers, each with:              |    compare policies: relevance-only  |
   a profile, a knowledge state,        |    vs diversity-aware vs baseline)   |
   expressed beliefs)                   |        |                             |
        ^                               |        v                             |
        |                               |   THE FEED (this round)              |
        +---------- reads feed ---------+                                      |
        |                               +--------------------------------------+
        |
        | after reading, each round:
        +--> knowledge state updates (knows more, or heard it already)
        +--> expressed beliefs / interpretation may shift
        |
        +--> updated state goes back to the EVALUATOR PANEL next round
             (an article is only useful if it tells the reader
              something they do not already know)

  RESEARCHERS (us, outside the loop)
        measure the reader agents at set intervals:
        factual knowledge, interpretation of an event, expressed opinion
        (measured with indirect questions, not "are you left or right?")
```

## Who controls what

- Publishers control the articles, and can slant framing or leave facts out.
- The platform controls the pool and the ranking policy. That policy box is
  the only place we intervene.
- The evaluator panel controls the scores the policy runs on. Those models
  carry their own biases, which is why we use several and track where they
  disagree.

## What can be gamed or go wrong

- Publishers can write to please the ranking policy or the evaluators.
- Evaluators can agree with each other and still all be wrong in the same
  direction. Agreement is not neutrality.
- Reader agents are not people. Wording of the questions we ask them can move
  the answers, so question-wording sensitivity is tested separately.

## Assumptions and boundaries

- We model the platform feed only. Readers also learn from the external
  world; we acknowledge it as background knowledge and do not simulate it.
- An article's utility is relative to the reader's current knowledge state
  and decays as the reader encounters similar claims.
- Reader agents and evaluator agents are separate sets of models.
