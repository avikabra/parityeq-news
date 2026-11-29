# Literature Review — ParityEQ News, Final Project Direction

Group 2: Avi Kabra, Snikitha Banda, Thomas Papavramidis. CPSC 4640.
Purpose: what the field has already established, what is still open, and where
our pivot (static reranking -> dynamic LLM-agent experiment) can honestly
claim novelty. Every paper cited below was verified to exist (title, authors,
year, venue) before being included. Where a claim about a paper's contents is
less certain, that is said.

## 1. What is established

**Fairness and diversity in ranking is a solved-form problem, many times
over.** Singh and Joachims (KDD 2018) framed fairness in ranking as fair
allocation of exposure, with algorithms that maximise user utility subject to
exposure constraints. Singh and Joachims (NeurIPS 2019) extended this to
policy learning for fairness in ranking, and Morik, Singh, Hong, and Joachims
(SIGIR 2020) handled the dynamic case, where a controller keeps fairness
holding over a sequence of rankings rather than in one ranking. Our midterm's
objective (balance lean, repetition, and frame concentration at a small
utility cost) sits squarely in this tradition. It is good work to build on;
it is not, by itself, new.

**Diversification by repulsion is also established.** Determinantal point
processes (DPPs) are the standard tool for selecting sets that are both
relevant and mutually dissimilar, used in summarisation and recommendation;
Chen, Zhang, and Zhou (NeurIPS 2018) made greedy DPP MAP inference fast
enough for real-time recommendation and validated it in an online A/B test.
Maximal marginal relevance is the older heuristic in the same family. A new
diversification objective would need a strong reason to exist.

**The filter-bubble evidence on real platforms is more measured than the
popular story.** Bakshy, Messing, and Adamic (Science, 2015), using data
from 10.1 million Facebook users, found that the ranking algorithm reduced
cross-cutting exposure modestly, while users' own choices and friend
networks reduced it more. Flaxman, Goel, and Rao (Public Opinion Quarterly,
2016) similarly found that search and social use was associated with both
more ideologically diverse and more polarised consumption. On the normative
side, Helberger (Digital Journalism, 2019) set out what democratic roles
news recommenders could serve, and Möller, Odijk, and Helberger (2020,
arXiv:2012.10185) worked on turning those normative notions of diversity
into measurable quantities. "Diversity is good" is not a contribution;
specifying which diversity, for whom, and measuring its effect over time is
closer to one.

**Long-run feedback effects are known in theory, mostly studied with simple
models.** Jiang, Chiappa, Lattimore, György, and Kohli (AIES 2019) modelled
the recommender and the user as a coupled dynamical system and showed
conditions under which user interests degenerate over time, separating the
echo-chamber effect from the filter-bubble effect. Morik et al. (2020,
above) is the ranking-side counterpart. These models use stylised user
dynamics, not readers who process text.

**LLM-as-a-judge works, with documented biases, and panels help.** Zheng et
al. (NeurIPS 2023, Datasets and Benchmarks) showed a strong LLM judge agrees
with human preferences at roughly human-to-human levels, and documented
position bias, verbosity bias, and self-enhancement bias. Panickssery,
Bowman, and Feng (NeurIPS 2024) showed evaluators can recognise and favour
their own generations, with self-preference strength tracking
self-recognition. Verga et al. (2024, arXiv:2404.18796) showed a panel of
smaller models from disjoint families ("PoLL") can beat a single large
judge, with less intra-model bias and lower cost. Two lessons for us: never
use one judge, and never let a model judge text it generated itself.

**Simulating users with LLM agents is an active, populated area.** Park et
al. (UIST 2023) built generative agents with memory, reflection, and
planning that produce believable social behaviour. In recommendation
specifically: Agent4Rec (Zhang, Chen, Sheng, Wang, and Chua, SIGIR 2024)
simulates 1,000 LLM users interacting page-by-page with recommenders to
evaluate them; RecAgent (Wang et al., arXiv:2306.02552; ACM TOIS 2025) gives
agents profile, memory, and action modules, lets them interact socially, and
already uses the setup to study information cocoons and conformity. Argyle et
al. (Political Analysis, 2023) showed conditioned LLMs can reproduce human
survey response distributions ("silicon samples"). Nobody in this project
should claim that "using LLM agents to simulate readers" is new. It is not.

**LLM-agent opinion dynamics and feed-algorithm simulation exist too.**
Chuang et al. (NAACL Findings, 2024) simulated opinion dynamics with
networks of LLM agents and found a strong built-in bias toward accurate
information and consensus, with fragmentation appearing only after
confirmation bias was induced by prompting. Chuang et al. (EMNLP Findings,
2024) further showed demographic role-play alone aligns LLM agents poorly
with humans, while seeding agents with beliefs from empirical belief
networks helps. Most directly, Törnberg, Valeeva, Uitermark, and Bail
(2023, arXiv:2310.05984) simulated social media with ANES-based LLM personas
to compare three news feed algorithms, and Bojić, Dodevska, Deldjoo, and
Pantelić (ROEGEN workshop at RecSys 2024; arXiv:2502.00055) built a
playground in which LLM agents under different recommendation scenarios show
different engagement and polarisation. Comparing feed policies inside an LLM
simulation has been done.

**Measuring "opinion" from an LLM is itself a research problem.** Santurkar
et al. (ICML 2023) found the opinions LLMs express are substantially
misaligned with every US demographic group they tested, and steering helps
only partly. Combined with Chuang et al.'s wording and prompting findings,
the safe conclusion is: an agent's answer to a direct political question is
partly a property of the question and the model, not a clean readout of a
simulated belief.

## 2. What appears genuinely open

In the work surveyed, these pieces do not appear together, and some do not
appear at all:

- **Utility that depends on what the reader already knows.** Existing
  simulators personalise from a fixed profile or preference history. An
  explicit, claim-level knowledge state, where the same article is worth a
  lot to a reader who has not seen its claims and nearly nothing to a reader
  who has, with the ranking policy consuming that state each round, is not
  the design of Agent4Rec, RecAgent, Törnberg et al., or RecSysLLMsP as far
  as we could verify from their published descriptions.
- **Real ranking policies and a real article corpus.** Feed simulations
  mostly compare stylised rules (engagement ranking, following-only,
  bridging) over agent-generated posts. Running the established ranking
  literature's actual machinery (exposure-fair and diversity objectives,
  including our own J reranker) over a fixed corpus of real news articles,
  and comparing their long-run effects, appears open.
- **An independent multi-model evaluator panel inside the loop.** PoLL-style
  panels have been used to evaluate model outputs. Using a panel of models
  from disjoint families to score each article against each reader's current
  state, and to rate the readers' own written answers when inferring
  opinion, is a different use, and the panel's disagreement becomes a report
  in its own right (where evaluators split is where the measurement is
  weakest).
- **Outcomes beyond engagement and discourse tone.** Knowledge gained,
  interpretation of a specific event, and indirectly inferred opinion,
  measured repeatedly over rounds with wording-sensitivity checks, is a
  richer outcome set than the engagement/polarisation measures used in the
  closest simulation work.
- **The same experiment on small local open models.** The simulation
  literature runs on frontier API models. Whether the qualitative findings
  survive on 1-3B local models, which is all we can run, is untested. That
  is a limitation and also a result worth reporting either way.

## 3. Draft novelty statement

**Paragraph version.** Ranking research can tell us what a fair or diverse
feed looks like on a single day; it cannot tell us what a ranking policy
does to a reader over weeks, because that experiment cannot be run on real
people. We run it on simulated readers whose knowledge is explicit: each
reader agent carries a claim-level record of what it has already learned,
and an article's utility is computed against that record, so information
loses value as the reader absorbs it. A panel of independent language
models, none of them the model that plays the readers, scores every article
against every reader's current state, and identical readers are exposed over
repeated rounds to three ranking policies (utility-only, our diversity-aware
reranker, and newest-first) drawn from a fixed pool of real news. We then
measure what the policies do to the readers: the facts they retain, how they
interpret a shared event, and the political lean of positions they express
when asked indirectly. The contribution is the dynamic comparison itself:
whether the policy that looks fairest in a static ranking still looks
fairest after its readers have had time to learn.

**30-second spoken version.** "Everyone knows how to balance one day's news
feed. Nobody can test what a ranking rule does to a reader over a month,
because you cannot run that experiment on real people. So we built readers:
AI agents with an explicit memory of what they already know, fed real news
by three different ranking rules, while a separate panel of AI models grades
every article against what each reader still needs to learn. Then we measure
which rule leaves its readers best informed, and whether it also moves what
they believe. The fairest feed on day one is not obviously the fairest feed
on day thirty, and we can show the difference."

## 4. Risks to the novelty claim

- **Törnberg et al. (2023)** is the nearest neighbour in spirit: LLM
  personas, alternative feed algorithms, simulation as the method of
  comparison. Our differences: their feeds rank agent-generated posts inside
  a social network and their outcomes are conversation quality (toxicity,
  cross-party interaction); ours ranks real published articles for
  individual readers and measures knowledge, interpretation, and inferred
  opinion. If our write-up sounds like "we simulated feeds too," we lose.
  The state-dependent utility and the outcome set are the separation.
- **RecSysLLMsP (Bojić et al., 2024/2025)** already compares recommendation
  scenarios (similarity vs plurality) and reports polarisation outcomes with
  LLM agents. Our differences: fixed real corpus instead of generated
  content, named ranking policies from the fairness/diversity literature
  rather than scenario labels, an evaluator panel independent of the reader
  model, and knowledge-state-dependent utility. This is the paper most
  likely to be raised against us, so it must be cited and distinguished
  explicitly, not discovered by the reader.
- **RecAgent (Wang et al., 2023/2025)** already simulates information
  cocoons with evolving LLM agents in a recommender setting. Our
  differences: RecAgent's agents act inside a social environment with
  friend interaction and advertisements; the recommender is background. In
  ours the ranking policy is the experimental variable, readers do not
  interact with each other, and article value is a function of the reader's
  claim-level knowledge.
- **Agent4Rec (Zhang et al., 2024)** establishes LLM agents as recommender
  evaluators, in entertainment domains, judging behaviour (watch, rate,
  exit). It does not study news, knowledge change, or opinion outcomes.
- **Chuang et al. (2024)** is a risk to our results, not just our claim: if
  LLM agents drift toward consensus and accuracy by default, a null or
  convergence result may say more about the models than about the policies.
  The design must include the wording-sensitivity checks and treat agent
  drift as a measured confound, and the report must say this plainly.
- **Santurkar et al. (2023) and the judge-bias literature** are risks to our
  opinion measurement specifically: both the readers' expressed opinions and
  the evaluators' ratings of them carry model priors. Indirect inference,
  multiple phrasings, and a multi-family panel reduce this; they do not
  remove it, and the novelty statement above is written to survive that
  caveat.

## References (all verified)

- Singh, A., & Joachims, T. (2018). Fairness of Exposure in Rankings. KDD 2018.
- Singh, A., & Joachims, T. (2019). Policy Learning for Fairness in Ranking. NeurIPS 2019.
- Morik, M., Singh, A., Hong, J., & Joachims, T. (2020). Controlling Fairness and Bias in Dynamic Learning-to-Rank. SIGIR 2020.
- Chen, L., Zhang, G., & Zhou, E. (2018). Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity. NeurIPS 2018.
- Pariser, E. (2011). The Filter Bubble: What the Internet Is Hiding from You. Penguin.
- Bakshy, E., Messing, S., & Adamic, L. A. (2015). Exposure to Ideologically Diverse News and Opinion on Facebook. Science, 348(6239), 1130-1132.
- Flaxman, S., Goel, S., & Rao, J. M. (2016). Filter Bubbles, Echo Chambers, and Online News Consumption. Public Opinion Quarterly, 80, 298-320.
- Helberger, N. (2019). On the Democratic Role of News Recommenders. Digital Journalism, 7(8), 993-1012.
- Möller, J., Odijk, D., & Helberger, N. (2020). Recommenders with a Mission: Assessing Diversity in News Recommendations. arXiv:2012.10185.
- Jiang, R., Chiappa, S., Lattimore, T., György, A., & Kohli, P. (2019). Degenerate Feedback Loops in Recommender Systems. AIES 2019 (arXiv:1902.10730).
- Zheng, L., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023, Datasets and Benchmarks (arXiv:2306.05685).
- Panickssery, A., Bowman, S. R., & Feng, S. (2024). LLM Evaluators Recognize and Favor Their Own Generations. NeurIPS 2024 (arXiv:2404.13076).
- Verga, P., et al. (2024). Replacing Judges with Juries: Evaluating LLM Generations with a Panel of Diverse Models. arXiv:2404.18796.
- Park, J. S., O'Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., & Bernstein, M. S. (2023). Generative Agents: Interactive Simulacra of Human Behavior. UIST 2023 (arXiv:2304.03442).
- Zhang, A., Chen, Y., Sheng, L., Wang, X., & Chua, T.-S. (2024). On Generative Agents in Recommendation (Agent4Rec). SIGIR 2024.
- Wang, L., et al. (2023/2025). User Behavior Simulation with Large Language Model Based Agents (RecAgent). arXiv:2306.02552; ACM Transactions on Information Systems, 2025.
- Argyle, L. P., Busby, E. C., Fulda, N., Gubler, J. R., Rytting, C., & Wingate, D. (2023). Out of One, Many: Using Language Models to Simulate Human Samples. Political Analysis, 31(3), 337-351.
- Santurkar, S., Durmus, E., Ladhak, F., Lee, C., Liang, P., & Hashimoto, T. (2023). Whose Opinions Do Language Models Reflect? ICML 2023.
- Chuang, Y.-S., et al. (2024). Simulating Opinion Dynamics with Networks of LLM-based Agents. Findings of NAACL 2024, 3326-3346.
- Chuang, Y.-S., et al. (2024). Beyond Demographics: Aligning Role-playing LLM-based Agents with Human Belief Networks. Findings of EMNLP 2024, 14010-14026.
- Törnberg, P., Valeeva, D., Uitermark, J., & Bail, C. (2023). Simulating Social Media Using Large Language Models to Evaluate Alternative News Feed Algorithms. arXiv:2310.05984.
- Bojić, L., Dodevska, Z., Deldjoo, Y., & Pantelić, N. (2024/2025). Towards Recommender Systems LLMs Playground (RecSysLLMsP): Exploring Polarization and Engagement in Simulated Social Networks. ROEGEN Workshop at RecSys 2024; arXiv:2502.00055.
