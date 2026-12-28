"""Rule tests for the Hanamikoji engine.  Run:  python -m pytest -q"""

import random

import pytest

from agents.baselines import HeuristicAgent, RandomAgent
from env.hanamikoji import (ACTIONS, GEISHA_VALUES, N_ACTIONS, NEUTRAL, HanamikojiEnv,
                            bootstrap_done,
                            HanamikojiGame)


def action_id(kind, payload):
    for i, (k, p) in enumerate(ACTIONS):
        if k == kind and p == payload:
            return i
    raise KeyError((kind, payload))


def test_action_space_size():
    assert N_ACTIONS == 7 + 28 + 84 + 406 + 7 + 2 == 534


def test_setup():
    g = HanamikojiGame()
    s = g.reset(seed=1)
    assert sum(GEISHA_VALUES) == 21
    assert sum(s.hands[0]) == 7  # 6 dealt + 1 drawn (starting player)
    assert sum(s.hands[1]) == 6
    assert len(s.deck) == 7
    assert s.removed is not None
    assert g.card_totals() == GEISHA_VALUES


def test_card_conservation_and_round_structure():
    g = HanamikojiGame()
    rng = random.Random(0)
    for seed in range(200):
        g.reset(seed=seed)
        start_round = g.state.round_num
        while not g.state.done and g.state.round_num == start_round:
            assert g.card_totals() == GEISHA_VALUES
            g.step(rng.choice(g.legal_actions()))
        if g.state.round_num == start_round:  # game ended in round 1
            s = g.state
            assert all(all(u) for u in s.used)
            assert sum(s.hands[0]) == sum(s.hands[1]) == 0
            assert s.deck == []
            # each player puts 1 secret + 2 (gift: own 2 + 1 from opp gift) + 2 + 2 = 8 total on sides
            assert sum(s.sides[0]) + sum(s.sides[1]) == 2 * (1 + 3 + 4)


def test_each_token_used_once():
    g = HanamikojiGame()
    g.reset(seed=3)
    p = g.state.current_player
    g.step(action_id("secret", next(i for i in range(7) if g.state.hands[p][i])))
    # back to player p later: no secret actions should be legal
    while g.state.current_player != p or g.state.pending is not None:
        g.step(g.legal_actions()[0])
    assert all(ACTIONS[a][0] != "secret" for a in g.legal_actions())


def test_gift_resolution():
    g = HanamikojiGame()
    g.reset(seed=0)
    s = g.state
    p, o = s.current_player, 1 - s.current_player
    s.hands[p] = [3, 2, 2, 0, 0, 0, 0]  # rig the hand (7 cards)
    gift = (1, 1, 1, 0, 0, 0, 0)
    g.step(action_id("gift", gift))
    assert s.current_player == o and s.pending["kind"] == "gift"
    assert set(g.legal_actions()) == {525, 526, 527}
    g.step(525 + 2)  # responder takes geisha 2
    assert s.sides[o][2] == 1 and sum(s.sides[o]) == 1
    assert s.sides[p][0] == 1 and s.sides[p][1] == 1 and sum(s.sides[p]) == 2
    assert s.current_player == o  # now it is the opponent's own turn


def test_competition_resolution():
    g = HanamikojiGame()
    g.reset(seed=0)
    s = g.state
    p, o = s.current_player, 1 - s.current_player
    s.hands[p] = [2, 2, 1, 1, 1, 0, 0]
    A, B = (2, 0, 0, 0, 0, 0, 0), (0, 2, 0, 0, 0, 0, 0)
    g.step(action_id("comp", (A, B)))
    g.step(533)  # responder takes set B
    assert s.sides[o] == list(B)
    assert s.sides[p] == list(A)


def test_tie_keeps_marker():
    g = HanamikojiGame()
    g.reset(seed=0)
    s = g.state
    s.markers = [1, NEUTRAL, NEUTRAL, NEUTRAL, NEUTRAL, NEUTRAL, NEUTRAL]
    s.sides = [[1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]]
    s.secret = [None, None]
    info = {}
    g._end_round(info)
    assert s.markers[0] == 1  # tie -> unchanged


def test_charm_beats_geisha_count():
    g = HanamikojiGame()
    g.reset(seed=0)
    s = g.state
    s.secret = [None, None]
    # P0 wins geishas 0,1,2,3 (4 geishas, 9 points); P1 wins 5,6 (9 points) -> no 11 yet
    s.sides = [[1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 1, 1]]
    g._end_round({})
    assert s.done and s.winner == 0  # 4 geishas
    g.reset(seed=0)
    s = g.state
    s.secret = [None, None]
    # P0: geishas 0-3 (4 geishas, 9 pts); P1: 4,5,6 (3+4+5 = 12 pts) -> charm wins
    s.sides = [[1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1]]
    g._end_round({})
    assert s.done and s.winner == 1


@pytest.mark.parametrize("agents", [(RandomAgent(0), RandomAgent(1)),
                                    (HeuristicAgent(0), RandomAgent(1))])
def test_games_terminate(agents):
    g = HanamikojiGame()
    for seed in range(300):
        g.reset(seed=seed)
        steps = 0
        while not g.state.done:
            assert g.legal_actions(), "no legal action in a live state"
            p = g.state.current_player
            g.step(agents[p].act(g, p))
            steps += 1
            assert steps < 1000


def test_observation_and_env_wrapper():
    env = HanamikojiEnv(opponent=RandomAgent(0), reward_mode="shaped", seed=0)
    obs, info = env.reset()
    assert obs.shape == (HanamikojiGame.OBS_SIZE,)
    rng = random.Random(0)
    done = False
    while not done:
        legal = info["action_mask"].nonzero()[0]
        obs, r, term, trunc, info = env.step(int(rng.choice(legal)))
        assert obs.shape == (HanamikojiGame.OBS_SIZE,)
        done = term or trunc


def test_three_round_rule_variant():
    g = HanamikojiGame(three_round_rule=True)
    rng = random.Random(0)
    for seed in range(300):
        g.reset(seed=seed)
        while not g.state.done:
            g.step(rng.choice(g.legal_actions()))
        assert g.state.round_num <= 3 and not g.state.truncated
    # after round 3 with no win condition: more charm wins
    g.reset(seed=1)
    s = g.state
    s.round_num, s.secret = 3, [None, None]
    s.sides = [[1, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0]]   # P0: 4 pts, P1: 2 pts
    g._end_round({})
    assert s.done and s.winner == 0


def test_all_four_actions_used_every_round():
    """At the end of EVERY round (not only round 1), both players have used all 4 tokens
    and have no cards left in hand."""
    g = HanamikojiGame()
    rng = random.Random(1)
    original = g._end_round
    rounds_checked = []

    def checked_end_round(info):
        s = g.state
        assert all(all(u) for u in s.used), s.used
        assert sum(s.hands[0]) == sum(s.hands[1]) == 0
        assert s.turns_in_round == 8
        rounds_checked.append(1)
        original(info)

    g._end_round = checked_end_round
    for seed in range(300):
        g.reset(seed=seed)
        while not g.state.done:
            g.step(rng.choice(g.legal_actions()))
    assert len(rounds_checked) > 300   # several rounds per game on average


def test_clone_keeps_three_round_rule():
    for rule in (False, True):
        g = HanamikojiGame(three_round_rule=rule)
        g.reset(seed=5)
        c = g.clone()
        assert c.three_round_rule is rule
        # the clone plays out exactly like the original
        rng_a, rng_b = random.Random(1), random.Random(1)
        while not g.state.done:
            g.step(rng_a.choice(g.legal_actions()))
            c.step(rng_b.choice(c.legal_actions()))
        assert c.state.winner == g.state.winner and c.state.round_num == g.state.round_num


def test_truncation_is_not_termination(monkeypatch):
    import env.hanamikoji as hk
    monkeypatch.setattr(hk, "MAX_ROUNDS", 1)  # force the safety cap after one round
    seen = 0
    for seed in range(30):
        env = HanamikojiEnv(RandomAgent(seed), seed=seed)
        obs, info = env.reset(seed=seed)
        rng = random.Random(seed)
        term = trunc = False
        while not (term or trunc):
            a = rng.choice([i for i, ok in enumerate(info["action_mask"]) if ok])
            obs, r, term, trunc, info = env.step(a)
        if trunc:
            seen += 1
            assert not term                           # a cap is not a real game end
            assert bootstrap_done(term, trunc) == 0.0  # DQN keeps bootstrapping
        else:
            assert bootstrap_done(term, trunc) == 1.0
    assert seen > 0
