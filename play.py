"""
Play Hanamikoji in the terminal against an agent (for the presentation demo).

    python -m scripts.play                                  # vs the heuristic agent
    python -m scripts.play --opponent runs/ppo_long         # vs a trained agent
    python -m scripts.play --opponent runs/ppo_long --greedy

You are player 0. On your turn the legal actions are listed with a number; type it.
"""

from __future__ import annotations

import argparse
import random

from agents.baselines import HeuristicAgent, RandomAgent
from env.hanamikoji import ACTIONS, GEISHA_VALUES, N_GEISHA, HanamikojiGame, describe_action

NAMES = [f"G{g}({GEISHA_VALUES[g]})" for g in range(N_GEISHA)]


def cards(counts):
    out = [f"G{g}" for g in range(N_GEISHA) for _ in range(counts[g])]
    return " ".join(out) if out else "-"


def show(game, me=0):
    s = game.state
    op = 1 - me
    print("\n" + "=" * 64)
    print(f"Round {s.round_num} | turn {s.turns_in_round + 1}/8")
    print("geisha      : " + "  ".join(f"{n:>6}" for n in NAMES))
    marks = {-1: "   .", me: "  YOU", op: "  OPP"}
    print("favor marker: " + "  ".join(f"{marks[m]:>6}" for m in s.markers))
    print("opp side    : " + "  ".join(f"{c:>6}" for c in s.sides[op]))
    print("your side   : " + "  ".join(f"{c:>6}" for c in s.sides[me]))
    print(f"your hand   : {cards(s.hands[me])}")
    if s.secret[me] is not None:
        print(f"your secret : G{s.secret[me]}")
    used = [n for n, u in zip(["Secret", "Discard", "Gift", "Competition"], s.used[me]) if u]
    print(f"you used    : {', '.join(used) if used else '-'}   |   opp hand: {sum(s.hands[op])} cards")
    print(f"charm       : you {game.charm(me)}  opp {game.charm(op)}")


def describe_for_human(game, a):
    kind, payload = ACTIONS[a]
    if kind == "resp_gift":
        return f"take G{payload}"
    if kind == "resp_comp":
        pair = game.state.pending["cards"][payload]
        return f"take pair [{cards(pair)}]"
    return describe_action(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponent", default="heuristic",
                    help="heuristic | random | path to a run folder (e.g. runs/ppo_long)")
    ap.add_argument("--greedy", action="store_true", help="PPO opponent plays its most likely action")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.opponent == "heuristic":
        bot = HeuristicAgent(1)
    elif args.opponent == "random":
        bot = RandomAgent(1)
    else:
        from eval.agents_io import load_agent
        bot = load_agent(args.opponent)
        if args.greedy and hasattr(bot, "deterministic"):
            bot.deterministic = True

    game = HanamikojiGame(seed=args.seed)
    game.reset(seed=args.seed if args.seed is not None else random.randrange(10**6),
               starting_player=random.randint(0, 1))
    me = 0
    while not game.state.done:
        s = game.state
        if s.current_player != me:
            a = bot.act(game, s.current_player)
            kind = ACTIONS[a][0]
            if kind in ("secret", "discard"):
                print(f"\n>> Opponent used {kind.upper()} (hidden cards)")
            else:
                print(f"\n>> Opponent: {describe_for_human(game, a)}")
            info = game.step(a)
        else:
            show(game, me)
            if s.pending is not None:
                if s.pending["kind"] == "gift":
                    print(f"\nOpponent offers GIFT: {cards(s.pending['cards'])}  - choose one card")
                else:
                    A, B = s.pending["cards"]
                    print(f"\nOpponent offers COMPETITION: [0] {cards(A)}   [1] {cards(B)}")
            legal = game.legal_actions()
            for i, a in enumerate(legal):
                print(f"  {i:>3}: {describe_for_human(game, a)}")
            choice = None
            while choice is None:
                raw = input("your choice> ").strip()
                if raw.isdigit() and int(raw) < len(legal):
                    choice = legal[int(raw)]
                else:
                    print("type one of the numbers above")
            info = game.step(choice)
        if info.get("round_ended"):
            print(f"\n*** end of round: charm you {info['charm'][me]} / opp {info['charm'][1 - me]}, "
                  f"geishas you {info['geishas'][me]} / opp {info['geishas'][1 - me]}")
    w = game.state.winner
    print("\n" + ("YOU WIN!" if w == me else "Draw." if w is None else "Opponent wins."))


if __name__ == "__main__":
    main()
