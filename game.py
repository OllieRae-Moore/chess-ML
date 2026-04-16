import chess
import time


def play_game(
    white_agent,
    black_agent,
    max_moves=200,
    verbose=False,
    move_delay_seconds=0.0,
):
    board = chess.Board()
    move_history = []
    for agent in (white_agent, black_agent):
        if hasattr(agent, "start_game"):
            agent.start_game()

    while not board.is_game_over() and len(move_history) < max_moves:
        agent = white_agent if board.turn == chess.WHITE else black_agent
        if hasattr(agent, "begin_turn"):
            agent.begin_turn(board)
        move = agent.choose_move(board)

        if move is None:
            break

        san_move = board.san(move)
        board.push(move)
        move_history.append(
            {
                "player": agent.name,
                "color": "white" if agent.color == chess.WHITE else "black",
                "uci": move.uci(),
                "san": san_move,
                "fen": board.fen(),
            }
        )

        if verbose:
            turn_number = len(move_history)
            print(f"{turn_number:03d}. {agent.name} ({move_history[-1]['color']}): {san_move}")
            print(board)
            print()

        if move_delay_seconds > 0.0:
            time.sleep(move_delay_seconds)

    outcome = board.outcome()
    if outcome is None:
        winner = "none"
    elif outcome.winner is chess.WHITE:
        winner = "white"
    elif outcome.winner is chess.BLACK:
        winner = "black"
    else:
        winner = "draw"

    return {
        "result": board.result(),
        "moves": len(move_history),
        "final_fen": board.fen(),
        "game_over_reason": str(outcome) if outcome else "max moves reached",
        "winner": winner,
        "move_history": move_history,
    }
