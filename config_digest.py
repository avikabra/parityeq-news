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
EPS_VALUES = [0.0, 0.05, 0.10, 0.20, 0.40]

CLAIM_THRESHOLD = 0.45    # TF-IDF cosine for "same claim" (as in the Oct 13 prototype)
USE_EMBEDDINGS = False
EMBEDDING_THRESHOLD = 0.75

FRESH_HALF_LIFE_HOURS = 24.0   # fresh(a) = 2^(-age_hours / 24)

# Ingestion windows. Digest time T is the end of the window (23:59 ET on the last day).
WINDOWS = {
    "A": {"label": "Oct 1-3, 2026", "start": "20261001000000", "end": "20261003235959",
          "digest_time_utc": "2026-10-04T03:59:59Z", "display_date": "October 3, 2026"},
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
MAX_PER_TOPIC = 15        # GDELT records kept per topic query (by GDELT rank)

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
DELAY = 1.0
TIMEOUT = 20
GDELT_TIMEOUT = 90        # the DOC API is slow on broad multi-day queries; 20s was not enough
QUERY_PACE_SECONDS = 45   # pause between topic queries; GDELT 429s escalate if you do not
USER_AGENT = "Mozilla/5.0 (CPSC 4640 course project; academic research)"
SEED = 4640
RANDOM_STARTS = 5
RANDOM_SHUFFLES = 200
