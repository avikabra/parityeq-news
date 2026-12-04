"""Write the questionnaires the seven-day flow will use, for review before
run_flow.py. Optional: run_flow writes any that are missing itself.

Usage: python make_questionnaire.py [--days 7]

For every day and every story in that day's pool, the generator model writes
the story's questionnaire once into docs/loop_questionnaires.json, each
question marked contested or not; the flow asks a story's first three
contested questions. Edit the file to review or fix a question; run_flow
reads it as written.
"""
import argparse

import run_flow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    args = ap.parse_args()
    run_flow.preflight()
    for window, day in run_flow.day_list(args.days):
        arts, stories = run_flow.load_day(window, day)
        for k, (topic, story) in enumerate(stories):
            qs = run_flow.story_questions(day, k, story)
            print("%s · %s · %s: %d contested questions asked"
                  % (day, topic, story[0]["title"], len(qs)), flush=True)
    print("wrote", run_flow.EVENT_PATH)


if __name__ == "__main__":
    main()
