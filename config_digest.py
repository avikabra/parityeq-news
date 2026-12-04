# ParityEQ News — daily digest settings.
# The digest is the unit (not a single event). Same pool of the day's news,
# 3 sample users who differ only in topic affinity, and a before/after screen.

DIGEST_SIZE = 10          # articles on one digest screen
TOP_M = 3                 # the top slots the objective's frame term looks at

# Objective: J = w_L * L + w_R * R + w_F * F  (lean imbalance + claim repetition
# + frame concentration), minimised subject to the utility floor and the
# top-3 claim-coverage floor in run_digest.py.
WEIGHTS = {"L": 1.0, "R": 1.0, "F": 1.0}
EPS = 0.05                # utility may give up at most this much vs the utility order
COVERAGE_FLOOR_FRAC = 0.95  # top-3 coverage must stay >= 95% of what greedy coverage gets
SET_BAND = 40               # digest set is searched within the top-40 by utility
FEED_BAND_UTILITY = 150     # feed optimisation universe: top-150 by utility plus
                            # the top-100 of each baseline order, capped by utility
FEED_WINDOW = 80            # swap repair optimises swaps touching the top-80 slots
L_DEPTH = 10                # lean tilt measured over the top 10 feed slots
R_DEPTH = 100               # claim repetition measured over the top 100 feed slots
SET_UTILITY_TOLERANCE = 0.05  # chosen set keeps >= 95% of the greedy set's total utility
EPS_VALUES = [0.0, 0.05, 0.10, 0.20, 0.40]

CLAIM_THRESHOLD = 0.45    # TF-IDF cosine for "same claim" (as in the Oct 13 prototype)
USE_EMBEDDINGS = False    # the daily feed keeps TF-IDF claim matching
EMBEDDING_THRESHOLD = 0.75
# The seven-day flow matches claims and clusters stories on Ollama embeddings,
# each article embedded once and cached. The thresholds are not yet calibrated
# on nomic-embed-text: check the per-day story counts run_flow prints.
EMBED_MODEL = "nomic-embed-text"
FLOW_EMBEDDINGS = True
FLOW_CLAIM_THRESHOLD = 0.85
FLOW_STORY_THRESHOLD = 0.80

FRESH_HALF_LIFE_HOURS = 24.0   # fresh(a) = 2^(-age_hours / 24)

# Utility blend (Avi, 2026-10-24): personalisation must not axe important news.
# U_u(a) = (PERSONAL_WEIGHT * topic_fit_u(a) + IMPORTANCE_WEIGHT * importance(a))
#          * (0.5 + 0.5 * fresh(a))
# importance(a) is user-independent: how widely the story was picked up across
# outlets (same-headline clusters in the pool) + its GDELT prominence (rank).
PERSONAL_WEIGHT = 0.7
IMPORTANCE_WEIGHT = 0.3
IMPORTANCE_PICKUP_SHARE = 0.5   # within importance: cluster pickup vs GDELT rank

# Ingestion windows. Digest time T is the end of the window (23:59 ET on the last day).
WINDOWS = {
    "A": {"label": "Oct 1-3, 2026", "start": "20261001000000", "end": "20261003235959",
          "digest_time_utc": "2026-10-04T03:59:59Z", "display_date": "October 3, 2026"},
    # The 7-day loop reads Window A then A7: A7 holds only Oct 4-7, so Oct 1-3
    # stay exactly the stored Window A data.
    "A7": {"label": "Oct 4-7, 2026", "start": "20261004000000", "end": "20261007235959",
           "digest_time_utc": "2026-10-08T03:59:59Z", "display_date": "October 7, 2026"},
    "B": {"label": "Oct 10-12, 2026", "start": "20261010000000", "end": "20261012235959",
          "digest_time_utc": "2026-10-13T03:59:59Z", "display_date": "October 12, 2026"},
}

# Six topic queries per window (GDELT). Each topic also has keywords in scoring.py,
# used to score how much of an article is about that topic.
TOPICS = ["Government & Politics", "Economy & Jobs", "Health", "Technology",
          "Immigration & Courts", "Climate & Energy"]

TOPIC_QUERIES = {
    "Government & Politics": "(president OR congress OR senate OR election OR legislation) sourcelang:english",
    "Economy & Jobs": "(jobs OR unemployment OR inflation OR wages OR economy OR hiring) sourcelang:english",
    "Health": "(hospital OR vaccine OR disease OR patients OR healthcare OR doctor) sourcelang:english",
    "Technology": "(technology OR software OR artificial intelligence OR smartphone OR chip) sourcelang:english",
    "Immigration & Courts": "(immigration OR court OR judge OR ruling OR visa OR lawsuit) sourcelang:english",
    "Climate & Energy": "(climate OR emissions OR hurricane OR energy OR solar OR flood) sourcelang:english",
}
# Pool construction (Avi, 2026-10-24): articles are pulled ONCE per topic per
# window and cached forever; every run and every user reuses the same pool.
# Records are sliced into days locally by seendate.
# Target pool: 500 articles per day, with a guaranteed minimum of 5 per topic per day.
POOL_PER_DAY = 500
MIN_PER_TOPIC_PER_DAY = 5
MAX_RECORDS_PER_QUERY = 250   # GDELT's own per-call cap; one call per topic per window

# Bulk ingestion (the live path): GDELT 2.0 Mentions files, 96 slices per day.
# Per day we download texts for the most-mentioned URLs first (per-domain cap
# for diversity), score topics from the text, then assemble the 500/day pool.
BULK_FETCH_PER_DAY = 2500
BULK_PER_DOMAIN_CAP = 40

# The 3 sample users. Topic affinity 0..1 only. Political lean is never an input.
USERS = [
    {"id": "user1", "name": "User 1 — Policy & Economy",
     "affinity": {"Government & Politics": 0.9, "Economy & Jobs": 0.9,
                  "Immigration & Courts": 0.6, "Health": 0.3, "Technology": 0.3,
                  "Climate & Energy": 0.2}},
    {"id": "user2", "name": "User 2 — Health & Tech",
     "affinity": {"Health": 0.9, "Technology": 0.9, "Climate & Energy": 0.5,
                  "Economy & Jobs": 0.4, "Government & Politics": 0.3,
                  "Immigration & Courts": 0.2}},
    {"id": "user3", "name": "User 3 — Courts & Climate",
     "affinity": {"Immigration & Courts": 0.9, "Climate & Energy": 0.9,
                  "Government & Politics": 0.6, "Health": 0.4, "Economy & Jobs": 0.3,
                  "Technology": 0.2}},
]

# Downloading (as in the prototype)
MIN_WORDS = 150
DELAY = 0.5
TIMEOUT = 20
GDELT_TIMEOUT = 90        # the DOC API is slow on broad multi-day queries; 20s was not enough
QUERY_PACE_SECONDS = 120  # pause between topic queries; GDELT 429s escalate if you do not
USER_AGENT = "Mozilla/5.0 (CPSC 4640 course project; academic research)"
SEED = 4640
RANDOM_STARTS = 5
RANDOM_SHUFFLES = 200

# Flow (docs/flow-diagram.png): two groups of made-up people, one model each.
DEMOGRAPHIC_MODEL = "qwen3.5:4b"   # Qwen3.5-4B, inside the optimizer loop
EVALUATION_MODEL = "phi4-mini"     # Phi-4-mini, held out until Stage 6
NO_THINK_MODELS = {DEMOGRAPHIC_MODEL}  # thinking off: it multiplies every call's cost
DEMOGRAPHIC_SIZE = 15   # 2 model calls per person per version tried, so keep it 10-20
EVALUATION_SIZE = 100
FLOW_WEIGHTS = {"article": 1.0, "movement": 1.0}
FLOW_REFERENCE_ORDERS = 3  # shuffled full-coverage reads averaged into the excess-shift reference
UNDECIDED_MAX_DISTANCE = 1.0  # mean contested distance from the middle before reading
# Shares the made-up people are drawn from. Age and politics approximate US
# adults (2020 Census adult age bands; Gallup 2025 ideology rescaled over the three
# groups); knowledge and openness are assumptions.
POPULATION = {
    "age": {"18 to 29": 0.207, "30 to 49": 0.328, "50 to 64": 0.248, "65 or older": 0.217},
    "politics": {"liberal": 0.29, "moderate": 0.34, "conservative": 0.37},
    "knowledge": {"know a lot about": 0.2, "know a little about": 0.5,
                  "know almost nothing about": 0.3},
    "openness": {"change your mind easily": 0.3, "sometimes change your mind": 0.45,
                 "almost never change your mind": 0.25},
}
