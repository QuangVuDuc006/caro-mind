EMPTY = 0
PLAYER_X = 1
PLAYER_O = -1
PLAYERS = (PLAYER_X, PLAYER_O)


def opponent(player: int) -> int:
    if player not in PLAYERS:
        raise ValueError(f"Unknown player: {player}")
    return -player
