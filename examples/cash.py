"""Бот пропускает все ходы и сохраняет стартовую сумму.
Сравните с ним свою стратегию после вычета комиссий.
"""


def init(meta):
    return {}


def act(obs, state):
    return {"type": "NOOP"}, state
