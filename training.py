import chess

from game_history import append_conclusive_game
from game import play_game


PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

DRAW_REWARD = -0.2
MOVE_CAP_PENALTY = -0.1


def material_score(board):
    score = 0

    for piece_type, value in PIECE_VALUES.items():
        white_count = len(board.pieces(piece_type, chess.WHITE))
        black_count = len(board.pieces(piece_type, chess.BLACK))
        score += value * (white_count - black_count)

    return score


def reward_from_game(result, color):
    if result["result"] == "1-0":
        return 1.0 if color == chess.WHITE else -1.0
    if result["result"] == "0-1":
        return 1.0 if color == chess.BLACK else -1.0
    if result["result"] == "1/2-1/2":
        return DRAW_REWARD

    board = chess.Board(result["final_fen"])
    normalized_material = material_score(board) / 39.0
    perspective_material = normalized_material if color == chess.WHITE else -normalized_material
    return perspective_material + MOVE_CAP_PENALTY


def summarize_opening(move_history, limit=10):
    san_moves = [move["san"] for move in move_history[:limit]]
    return " ".join(san_moves) if san_moves else "no moves"


def train_agents(
    white_agent,
    black_agent,
    games=50,
    max_moves=200,
    verbose_games=False,
    print_progress=True,
    start_game_number=1,
    move_delay_seconds=0.0,
):
    history = []

    for game_offset in range(games):
        game_number = start_game_number + game_offset
        result = play_game(
            white_agent,
            black_agent,
            max_moves=max_moves,
            verbose=verbose_games,
            move_delay_seconds=move_delay_seconds,
        )
        saved_game = append_conclusive_game(
            result,
            white_agent.name,
            black_agent.name,
            source="training",
            game_number=game_number,
        )

        white_reward = reward_from_game(result, chess.WHITE)
        black_reward = reward_from_game(result, chess.BLACK)
        final_board = chess.Board(result["final_fen"])

        if hasattr(white_agent, "learn_from_game"):
            white_agent.learn_from_game(white_reward, final_board)
        if hasattr(black_agent, "learn_from_game"):
            black_agent.learn_from_game(black_reward, final_board)
        if hasattr(white_agent, "record_game_result"):
            white_agent.record_game_result(result["result"])
        if hasattr(black_agent, "record_game_result"):
            black_agent.record_game_result(result["result"])

        game_summary = {
            "game": game_number,
            "result": result["result"],
            "moves": result["moves"],
            "winner": result["winner"],
            "termination": result["game_over_reason"],
            "saved": saved_game,
            "white_reward": white_reward,
            "black_reward": black_reward,
            "opening": summarize_opening(result["move_history"]),
        }
        history.append(game_summary)

        if print_progress:
            print(
                f"Game {game_number:03d} | Result {game_summary['result']} | "
                f"Winner {game_summary['winner']} | Moves {game_summary['moves']} | "
                f"White reward {white_reward:+.2f} | Black reward {black_reward:+.2f}"
            )
            print(f"Saved to history: {'yes' if saved_game else 'no'}")
            print(f"Termination: {game_summary['termination']}")
            print(f"Opening: {game_summary['opening']}")
            print(
                f"White epsilon: {getattr(white_agent, 'exploration_rate', 0.0):.3f} | "
                f"Black epsilon: {getattr(black_agent, 'exploration_rate', 0.0):.3f}"
            )
            print(
                f"White replay size: {getattr(white_agent, 'learned_positions', lambda: 0)()} | "
                f"Black replay size: {getattr(black_agent, 'learned_positions', lambda: 0)()}"
            )
            print(
                f"White train steps: {getattr(white_agent, 'training_steps', 0)} | "
                f"Black train steps: {getattr(black_agent, 'training_steps', 0)}"
            )
            print()

    return history


def print_training_summary(history):
    white_wins = sum(1 for game in history if game["result"] == "1-0")
    black_wins = sum(1 for game in history if game["result"] == "0-1")
    draws = sum(1 for game in history if game["result"] == "1/2-1/2")
    unfinished = sum(1 for game in history if game["result"] == "*")

    print("Training summary:")
    print(f"Games played: {len(history)}")
    print(f"White wins: {white_wins}")
    print(f"Black wins: {black_wins}")
    print(f"Draws: {draws}")
    print(f"Unfinished at move cap: {unfinished}")
