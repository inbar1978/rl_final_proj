"""
Hanamikoji game engine for reinforcement learning.

Rules implemented (verify against the official rulebook!):
- 7 geishas with charm values [2, 2, 2, 3, 3, 4, 5]. Each geisha has as many
  item cards as her value -> 21 cards in total.
- Round setup: shuffle, remove 1 card face down (unused this round), deal 6 to
  each player, 8 remain in the draw pile.
- On each turn the active player draws 1 card, then uses one of their 4 unused
  action tokens:
    0 SECRET      keep 1 card face down; scored for its owner at round end.
    1 DISCARD     put 2 cards face down; out of the round.
    2 GIFT        reveal 3 cards; opponent takes 1, the offerer gets the other 2.
    3 COMPETITION reveal 2 pairs; opponent takes one pair, offerer gets the other.
- After 8 turns (4 per player) the round ends: secrets are revealed, and for
  each geisha the player with more cards on their side moves her marker to
  their side. On a tie the marker stays where it is.
- Win check: a player with >= 11 charm points wins; otherwise a player with
  >= 4 geishas wins. Otherwise a new round starts (markers stay, the other
  player starts, all cards are reshuffled).

Cards of the same geisha are indistinguishable, so hands and sides are stored
as count vectors of length 7. Actions are encoded as integers 0..533
(see ACTIONS below), which makes masking for DQN / PPO straightforward.
"""

from __future__ import annotations

import copy
import itertools
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_GEISHA = 7
GEISHA_VALUES = [2, 2, 2, 3, 3, 4, 5]
TOTAL_CHARM = sum(GEISHA_VALUES)  # 21
WIN_CHARM = 11
WIN_GEISHAS = 4
HAND_SIZE = 6
TURNS_PER_ROUND = 8
MAX_ROUNDS = 10  # safety cap -> truncation (draw); real games end much sooner


def bootstrap_done(terminated: bool, truncated: bool) -> float:
    """Flag stored with a transition for TD targets: 1 only on a real game end.
    A truncated game (MAX_ROUNDS cap) is not a true terminal state, so the target
    still bootstraps from the next state."""
    return float(terminated)

SECRET, DISCARD, GIFT, COMPETITION = 0, 1, 2, 3
ACTION_NAMES = ["SECRET", "DISCARD", "GIFT", "COMPETITION"]

NEUTRAL = -1  # marker value when no player owns a geisha


def _multisets(size: int) -> list[tuple[int, ...]]:
    """All multisets of geisha types of a given size, as count vectors."""
    result = []
    for combo in itertools.combinations_with_replacement(range(N_GEISHA), size):
        counts = [0] * N_GEISHA
        for g in combo:
            counts[g] += 1
        result.append(tuple(counts))
    return result


PAIRS = _multisets(2)      # 28
TRIPLES = _multisets(3)    # 84
COMP_SPLITS = [(i, j) for i in range(len(PAIRS)) for j in range(i, len(PAIRS))]  # 406

# Global action table: each entry is (kind, payload)
#   ("secret", g) | ("discard", counts) | ("gift", counts)
#   ("comp", (countsA, countsB)) | ("resp_gift", g) | ("resp_comp", k)
ACTIONS: list[tuple[str, object]] = []
ACTIONS += [("secret", g) for g in range(N_GEISHA)]
ACTIONS += [("discard", p) for p in PAIRS]
ACTIONS += [("gift", t) for t in TRIPLES]
ACTIONS += [("comp", (PAIRS[i], PAIRS[j])) for i, j in COMP_SPLITS]
ACTIONS += [("resp_gift", g) for g in range(N_GEISHA)]
ACTIONS += [("resp_comp", k) for k in range(2)]
N_ACTIONS = len(ACTIONS)  # 534

KIND_TO_TOKEN = {"secret": SECRET, "discard": DISCARD, "gift": GIFT, "comp": COMPETITION}


def _fits(counts, hand) -> bool:
    return all(c <= h for c, h in zip(counts, hand))


def _add(a, b):
    return [x + y for x, y in zip(a, b)]


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def describe_action(action: int) -> str:
    kind, payload = ACTIONS[action]
    def cards(c):
        return "+".join(f"G{g}" for g in range(N_GEISHA) for _ in range(c[g]))
    if kind == "secret" or kind == "resp_gift":
        return f"{kind}(G{payload})"
    if kind in ("discard", "gift"):
        return f"{kind}({cards(payload)})"
    if kind == "comp":
        a, b = payload
        return f"comp([{cards(a)}] vs [{cards(b)}])"
    return f"resp_comp(set {payload})"


# ---------------------------------------------------------------------------
# Game state
# ---------------------------------------------------------------------------
@dataclass
class GameState:
    hands: list = field(default_factory=lambda: [[0] * N_GEISHA, [0] * N_GEISHA])
    sides: list = field(default_factory=lambda: [[0] * N_GEISHA, [0] * N_GEISHA])
    secret: list = field(default_factory=lambda: [None, None])
    discards: list = field(default_factory=lambda: [[0] * N_GEISHA, [0] * N_GEISHA])
    used: list = field(default_factory=lambda: [[False] * 4, [False] * 4])
    markers: list = field(default_factory=lambda: [NEUTRAL] * N_GEISHA)
    deck: list = field(default_factory=list)
    removed: Optional[int] = None
    pending: Optional[dict] = None      # {"kind": "gift"/"comp", "offerer": p, "cards": ...}
    current_player: int = 0
    round_starter: int = 0
    round_num: int = 1
    turns_in_round: int = 0
    done: bool = False
    truncated: bool = False
    winner: Optional[int] = None
    history: list = field(default_factory=list)  # (player, action) pairs


class HanamikojiGame:
    """Two-player game core. Both players act through `step`."""

    def __init__(self, seed: Optional[int] = None, three_round_rule: bool = False):
        """
        three_round_rule: variant found in some printings of the rulebook. If nobody has
        won after round 3, the player with more charm points wins (equal points = draw).
        Default False (play until someone wins), which is what all reported results use;
        in our simulations only 2-7% of games go beyond round 3.
        """
        self.rng = random.Random(seed)
        self.state = GameState()
        self.three_round_rule = three_round_rule

    # ------------------------------------------------------------------ setup
    def reset(self, seed: Optional[int] = None, starting_player: int = 0) -> GameState:
        if seed is not None:
            self.rng = random.Random(seed)
        self.state = GameState()
        self._legal_key = None  # invalidate cache (also do this after editing state by hand)
        self.state.round_starter = starting_player
        self._start_round()
        return self.state

    def _start_round(self):
        s = self.state
        deck = [g for g in range(N_GEISHA) for _ in range(GEISHA_VALUES[g])]
        self.rng.shuffle(deck)
        s.removed = deck.pop()
        s.hands = [[0] * N_GEISHA, [0] * N_GEISHA]
        for p in (0, 1):
            for _ in range(HAND_SIZE):
                s.hands[p][deck.pop()] += 1
        s.deck = deck
        s.sides = [[0] * N_GEISHA, [0] * N_GEISHA]
        s.secret = [None, None]
        s.discards = [[0] * N_GEISHA, [0] * N_GEISHA]
        s.used = [[False] * 4, [False] * 4]
        s.pending = None
        s.turns_in_round = 0
        s.current_player = s.round_starter
        self._draw(s.current_player)

    def _draw(self, p: int):
        s = self.state
        if s.deck:
            s.hands[p][s.deck.pop()] += 1

    # ---------------------------------------------------------------- queries
    def legal_actions(self) -> list[int]:
        """Legal action ids, cached per (state object, history length).
        If you edit game.state by hand (tests, debugging), set game._legal_key = None."""
        key = (id(self.state), len(self.state.history))
        if getattr(self, "_legal_key", None) == key:
            return self._legal_cache
        self._legal_cache = self._compute_legal()
        self._legal_key = key
        return self._legal_cache

    def _compute_legal(self) -> list[int]:
        s = self.state
        if s.done:
            return []
        p = s.current_player
        if s.pending is not None:
            if s.pending["kind"] == "gift":
                return [525 + g for g in range(N_GEISHA) if s.pending["cards"][g] > 0]
            return [532, 533]
        hand = s.hands[p]
        legal = []
        for a, (kind, payload) in enumerate(ACTIONS):
            if kind in ("resp_gift", "resp_comp"):
                continue
            if s.used[p][KIND_TO_TOKEN[kind]]:
                continue
            if kind == "secret":
                ok = hand[payload] > 0
            elif kind == "comp":
                ok = _fits(_add(payload[0], payload[1]), hand)
            else:
                ok = _fits(payload, hand)
            if ok:
                legal.append(a)
        return legal

    def action_mask(self) -> np.ndarray:
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[self.legal_actions()] = True
        return mask

    # ------------------------------------------------------------------- step
    def step(self, action: int) -> dict:
        """Apply `action` for the current player. Returns an info dict."""
        s = self.state
        assert not s.done, "game is over"
        if action not in set(self.legal_actions()):
            raise ValueError(f"illegal action {action} ({describe_action(action)})")
        p = s.current_player
        o = 1 - p
        kind, payload = ACTIONS[action]
        s.history.append((p, action))
        info = {"round_ended": False}

        if kind == "secret":
            s.hands[p][payload] -= 1
            s.secret[p] = payload
            s.used[p][SECRET] = True
            self._end_turn(info)
        elif kind == "discard":
            s.hands[p] = _sub(s.hands[p], payload)
            s.discards[p] = _add(s.discards[p], payload)
            s.used[p][DISCARD] = True
            self._end_turn(info)
        elif kind == "gift":
            s.hands[p] = _sub(s.hands[p], payload)
            s.used[p][GIFT] = True
            s.pending = {"kind": "gift", "offerer": p, "cards": list(payload)}
            s.current_player = o  # opponent must respond
        elif kind == "comp":
            a, b = payload
            s.hands[p] = _sub(_sub(s.hands[p], a), b)
            s.used[p][COMPETITION] = True
            s.pending = {"kind": "comp", "offerer": p, "cards": (list(a), list(b))}
            s.current_player = o
        elif kind == "resp_gift":
            offerer = s.pending["offerer"]
            cards = s.pending["cards"]
            s.sides[p][payload] += 1               # responder takes 1
            cards[payload] -= 1
            s.sides[offerer] = _add(s.sides[offerer], cards)  # offerer keeps 2
            s.pending = None
            s.current_player = offerer
            self._end_turn(info)
        elif kind == "resp_comp":
            offerer = s.pending["offerer"]
            chosen = s.pending["cards"][payload]
            other = s.pending["cards"][1 - payload]
            s.sides[p] = _add(s.sides[p], chosen)
            s.sides[offerer] = _add(s.sides[offerer], other)
            s.pending = None
            s.current_player = offerer
            self._end_turn(info)
        return info

    def _end_turn(self, info: dict):
        """Called after the active player's main action is fully resolved."""
        s = self.state
        s.turns_in_round += 1
        if s.turns_in_round >= TURNS_PER_ROUND:
            self._end_round(info)
            return
        s.current_player = 1 - s.current_player
        self._draw(s.current_player)

    def _end_round(self, info: dict):
        s = self.state
        for p in (0, 1):
            if s.secret[p] is not None:
                s.sides[p][s.secret[p]] += 1
        s.secret = [None, None]  # revealed: now part of the sides
        for g in range(N_GEISHA):
            if s.sides[0][g] > s.sides[1][g]:
                s.markers[g] = 0
            elif s.sides[1][g] > s.sides[0][g]:
                s.markers[g] = 1
            # tie: marker stays where it is
        info["round_ended"] = True
        info["charm"] = [self.charm(0), self.charm(1)]
        info["geishas"] = [self.geisha_count(0), self.geisha_count(1)]

        winner = None
        for p in (0, 1):
            if self.charm(p) >= WIN_CHARM:
                winner = p
        if winner is None:
            for p in (0, 1):
                if self.geisha_count(p) >= WIN_GEISHAS:
                    winner = p
        if winner is not None:
            s.done, s.winner = True, winner
            return
        if getattr(self, "three_round_rule", False) and s.round_num >= 3:
            c0, c1 = self.charm(0), self.charm(1)
            s.done = True
            s.winner = 0 if c0 > c1 else (1 if c1 > c0 else None)
            return
        if s.round_num >= MAX_ROUNDS:
            s.done, s.truncated = True, True
            return
        s.round_num += 1
        s.round_starter = 1 - s.round_starter
        self._start_round()

    # ---------------------------------------------------------------- scoring
    def charm(self, p: int) -> int:
        return sum(GEISHA_VALUES[g] for g in range(N_GEISHA) if self.state.markers[g] == p)

    def geisha_count(self, p: int) -> int:
        return sum(1 for m in self.state.markers if m == p)

    # ------------------------------------------------------------ observation
    OBS_SIZE = 91

    def observation(self, p: int) -> np.ndarray:
        """Vector observation from player p's point of view (no hidden info)."""
        s = self.state
        o = 1 - p
        v = []
        v += [s.hands[p][g] / GEISHA_VALUES[g] for g in range(N_GEISHA)]          # 7
        v += [s.sides[p][g] / GEISHA_VALUES[g] for g in range(N_GEISHA)]          # 7
        v += [s.sides[o][g] / GEISHA_VALUES[g] for g in range(N_GEISHA)]          # 7
        for g in range(N_GEISHA):                                                 # 21
            m = s.markers[g]
            v += [float(m == p), float(m == o), float(m == NEUTRAL)]
        v += [float(x) for x in s.used[p]]                                        # 4
        v += [float(x) for x in s.used[o]]                                        # 4
        v += [float(s.secret[p] == g) for g in range(N_GEISHA)]                   # 7
        v += [s.discards[p][g] / 2 for g in range(N_GEISHA)]                      # 7
        gift = [0] * N_GEISHA
        comp_a = [0] * N_GEISHA
        comp_b = [0] * N_GEISHA
        phase = [1.0, 0.0, 0.0]
        if s.pending is not None and s.pending["offerer"] != p:
            if s.pending["kind"] == "gift":
                gift, phase = s.pending["cards"], [0.0, 1.0, 0.0]
            else:
                comp_a, comp_b = s.pending["cards"]
                phase = [0.0, 0.0, 1.0]
        v += [x / 3 for x in gift] + [x / 2 for x in comp_a] + [x / 2 for x in comp_b]  # 21
        v += phase                                                                # 3
        v += [s.round_num / MAX_ROUNDS, len(s.deck) / 8, sum(s.hands[o]) / 7]     # 3
        return np.asarray(v, dtype=np.float32)

    def hidden_opponent_hand(self, p: int) -> np.ndarray:
        """True opponent hand counts: a training target for opponent modelling."""
        return np.asarray(self.state.hands[1 - p], dtype=np.float32)

    # ------------------------------------------------------------------ utils
    def clone(self) -> "HanamikojiGame":
        g = HanamikojiGame.__new__(HanamikojiGame)
        g.rng = random.Random()
        g.rng.setstate(self.rng.getstate())
        g.state = copy.deepcopy(self.state)
        g.three_round_rule = getattr(self, "three_round_rule", False)  # keep the rule variant
        return g

    def card_totals(self) -> list[int]:
        """Count every card location; must equal GEISHA_VALUES (conservation)."""
        s = self.state
        tot = [0] * N_GEISHA
        for p in (0, 1):
            tot = _add(tot, s.hands[p])
            tot = _add(tot, s.sides[p])
            tot = _add(tot, s.discards[p])
            if s.secret[p] is not None:
                tot[s.secret[p]] += 1
        for g in s.deck:
            tot[g] += 1
        if s.removed is not None:
            tot[s.removed] += 1
        if s.pending is not None:
            if s.pending["kind"] == "gift":
                tot = _add(tot, s.pending["cards"])
            else:
                tot = _add(_add(tot, s.pending["cards"][0]), s.pending["cards"][1])
        return tot

    def render(self) -> str:
        s = self.state
        lines = [f"Round {s.round_num} | turn {s.turns_in_round} | player {s.current_player} to act"]
        lines.append("geisha : " + " ".join(f"G{g}({GEISHA_VALUES[g]})" for g in range(N_GEISHA)))
        lines.append("marker : " + "   ".join({-1: "-", 0: "0", 1: "1"}[m] for m in s.markers))
        for p in (0, 1):
            lines.append(f"P{p} side: {s.sides[p]}  hand: {s.hands[p]}  used: {s.used[p]}  "
                         f"charm={self.charm(p)} geishas={self.geisha_count(p)}")
        if s.pending:
            lines.append(f"pending {s.pending}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Single-agent wrapper (Gymnasium-style API) for training against a fixed opponent
# ---------------------------------------------------------------------------
class HanamikojiEnv:
    """
    The learning agent is `agent_id`; the opponent is any object with
    `act(game, player) -> action`. Opponent moves are played automatically.

    reward_mode:
      "sparse": +1 win, -1 loss, 0 otherwise (truncation = 0)
      "shaped": sparse reward + 0.1 * (my charm - opp charm)/21 at each round end
      "potential": sparse reward + potential-based shaping (Ng, Harada & Russell, 1999)
                   F = gamma * Phi(s') - Phi(s), with Phi = heuristic board evaluation.
                   Provably does not change the optimal policy, but gives a dense signal.
    """

    def __init__(self, opponent, reward_mode: str = "sparse", seed: Optional[int] = None,
                 random_start: bool = True, gamma: float = 0.99, potential_coef: float = 0.5):
        assert reward_mode in ("sparse", "shaped", "potential")
        self.game = HanamikojiGame(seed)
        self.opponent = opponent
        self.reward_mode = reward_mode
        self.gamma = gamma
        self.potential_coef = potential_coef
        self._phi = 0.0
        self.random_start = random_start
        self.agent_id = 0
        self._rng = random.Random(seed)
        self.n_actions = N_ACTIONS
        self.obs_size = HanamikojiGame.OBS_SIZE

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self._rng = random.Random(seed)
        self.agent_id = self._rng.randint(0, 1) if self.random_start else 0
        self.game.reset(seed=self._rng.randrange(2**31))
        reward = self._play_opponent()
        self._phi = self.potential()
        return self._obs(), {"action_mask": self.game.action_mask(), "pre_reward": reward}

    def step(self, action: int):
        info = self.game.step(action)
        reward = self._round_reward(info)
        reward += self._play_opponent()
        s = self.game.state
        if s.done:
            reward += self._terminal_reward()
        if self.reward_mode == "potential":
            phi_next = 0.0 if s.done else self.potential()
            reward += self.gamma * phi_next - self._phi
            self._phi = phi_next
        obs = self._obs()
        return obs, reward, s.done and not s.truncated, s.truncated, {
            "action_mask": self.game.action_mask() if not s.done else np.zeros(N_ACTIONS, bool),
            "winner": s.winner,
        }

    def _play_opponent(self) -> float:
        reward = 0.0
        s = self.game.state
        while not s.done and s.current_player != self.agent_id:
            a = self.opponent.act(self.game, s.current_player)
            info = self.game.step(a)
            reward += self._round_reward(info)
        return reward

    def _round_reward(self, info: dict) -> float:
        if self.reward_mode != "shaped" or not info.get("round_ended"):
            return 0.0
        me, op = self.agent_id, 1 - self.agent_id
        return 0.1 * (info["charm"][me] - info["charm"][op]) / TOTAL_CHARM

    def potential(self) -> float:
        """Phi(s): heuristic value of the board for the agent, scaled to about [-coef, coef]."""
        from agents.baselines import evaluate  # lazy import (avoids a circular import)
        s = self.game.state
        me, op = self.agent_id, 1 - self.agent_id
        mine = list(s.sides[me])
        if s.secret[me] is not None:
            mine[s.secret[me]] += 1
        return self.potential_coef * evaluate(mine, s.sides[op], s.markers, me) / TOTAL_CHARM

    def _terminal_reward(self) -> float:
        w = self.game.state.winner
        if w is None:
            return 0.0
        return 1.0 if w == self.agent_id else -1.0

    def _obs(self):
        return self.game.observation(self.agent_id)


# ---------------------------------------------------------------------------
# Static action features (for networks that generalise across similar actions)
# ---------------------------------------------------------------------------
def _build_action_features() -> np.ndarray:
    """
    One feature row per action describing WHAT the action does with cards, so that
    e.g. gift(G6,G6,G5) and gift(G6,G5,G5) get similar representations.
      [kind one-hot (6) | cards leaving hand (7) | cards surely to my side (7)
       | offered set A (7) | offered set B (7) | resp_comp index (2)
       | value removed from hand, value offered (2)]            -> 38 dims
    Counts are divided by 4 and values by 10 to keep features small.
    """
    kinds = ["secret", "discard", "gift", "comp", "resp_gift", "resp_comp"]
    feats = np.zeros((N_ACTIONS, 38), np.float32)
    v = np.asarray(GEISHA_VALUES, np.float32)
    for a, (kind, payload) in enumerate(ACTIONS):
        f = feats[a]
        f[kinds.index(kind)] = 1.0
        hand_out = np.zeros(7); mine = np.zeros(7); A = np.zeros(7); B = np.zeros(7)
        if kind == "secret":
            hand_out[payload] = 1; mine[payload] = 1
        elif kind == "discard":
            hand_out[:] = payload
        elif kind == "gift":
            hand_out[:] = payload; A[:] = payload
        elif kind == "comp":
            A[:] = payload[0]; B[:] = payload[1]; hand_out[:] = A + B
        elif kind == "resp_gift":
            mine[payload] = 1
        else:
            f[34 + payload] = 1.0
        f[6:13], f[13:20], f[20:27], f[27:34] = hand_out / 4, mine / 4, A / 4, B / 4
        f[36] = float(hand_out @ v) / 10
        f[37] = float((A + B) @ v) / 10
    return feats


ACTION_FEATURES = _build_action_features()
