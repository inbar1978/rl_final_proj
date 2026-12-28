"""Baseline agents: uniform random and a 1-ply greedy heuristic."""

from __future__ import annotations

import math
import random

from env.hanamikoji import ACTIONS, GEISHA_VALUES, N_GEISHA, NEUTRAL, _add, _sub


class RandomAgent:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def act(self, game, player):
        return self.rng.choice(game.legal_actions())


def evaluate(mine, opp, markers, player, hand=None, hand_weight=0.25):
    """
    Heuristic value of a position for `player`:
      sum_g value_g * tanh(lead_g)    (lead = my cards - opponent cards on geisha g)
      ties count for whoever currently owns the marker
      + a small bonus for high-value cards still in hand (future potential).
    """
    score = 0.0
    for g in range(N_GEISHA):
        d = mine[g] - opp[g]
        if d != 0:
            score += GEISHA_VALUES[g] * math.tanh(d)
        else:
            m = markers[g]
            score += 0.5 * GEISHA_VALUES[g] * (0 if m == NEUTRAL else (1 if m == player else -1))
    if hand is not None:
        score += hand_weight * sum(GEISHA_VALUES[g] * hand[g] for g in range(N_GEISHA)) / 5
    return score


class HeuristicAgent:
    """
    Greedy 1-ply agent. For GIFT / COMPETITION it assumes the opponent answers
    with the choice that is worst for us (minimax over the response).
    """

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def act(self, game, player):
        s = game.state
        o = 1 - player
        mine = list(s.sides[player])
        if s.secret[player] is not None:
            mine[s.secret[player]] += 1
        opp = list(s.sides[o])
        hand = s.hands[player]
        best, best_val = [], -1e9
        for a in game.legal_actions():
            kind, payload = ACTIONS[a]
            if kind == "secret":
                m = list(mine); m[payload] += 1
                val = evaluate(m, opp, s.markers, player, _sub(hand, [int(g == payload) for g in range(N_GEISHA)]))
            elif kind == "discard":
                val = evaluate(mine, opp, s.markers, player, _sub(hand, payload))
            elif kind == "gift":
                h = _sub(hand, payload)
                vals = []
                for g in range(N_GEISHA):
                    if payload[g]:
                        taken = [int(x == g) for x in range(N_GEISHA)]
                        vals.append(evaluate(_add(mine, _sub(payload, taken)), _add(opp, taken),
                                             s.markers, player, h))
                val = min(vals)
            elif kind == "comp":
                A, B = payload
                h = _sub(_sub(hand, A), B)
                val = min(evaluate(_add(mine, B), _add(opp, A), s.markers, player, h),
                          evaluate(_add(mine, A), _add(opp, B), s.markers, player, h))
            elif kind == "resp_gift":
                cards = s.pending["cards"]
                taken = [int(x == payload) for x in range(N_GEISHA)]
                val = evaluate(_add(mine, taken), _add(opp, _sub(cards, taken)), s.markers, player)
            else:  # resp_comp
                chosen = s.pending["cards"][payload]
                other = s.pending["cards"][1 - payload]
                val = evaluate(_add(mine, chosen), _add(opp, other), s.markers, player)
            if val > best_val + 1e-9:
                best, best_val = [a], val
            elif abs(val - best_val) <= 1e-9:
                best.append(a)
        return self.rng.choice(best)
