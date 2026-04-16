import ctypes
import os

from agent_storage import save_agents
from config import create_default_agents
from game_history import append_conclusive_game
from game import play_game
from training import print_training_summary, train_agents


VISIBLE_TRAINING_GAMES = 20
MAX_MOVES = 200
ECO_MOVE_DELAY_SECONDS = 0.02


def prompt_eco_mode():
    response = input("Run in eco mode to reduce laptop load? (y/N): ").strip().lower()
    return response in {"y", "yes"}


def set_windows_eco_priority():
    if os.name != "nt":
        return False

    process_handle = ctypes.windll.kernel32.GetCurrentProcess()
    idle_priority_class = 0x40
    return bool(ctypes.windll.kernel32.SetPriorityClass(process_handle, idle_priority_class))


def prompt_skip_games():
    response = input(
        "How many training games should run silently before the normal output? "
        "(press Enter for 0): "
    ).strip()

    if not response:
        return 0

    if not response.isdigit():
        print("Invalid input, using 0 skipped games.")
        return 0

    return int(response)


def main():
    white_agent, black_agent = create_default_agents()
    eco_mode = prompt_eco_mode()
    skipped_games = prompt_skip_games()
    move_delay_seconds = ECO_MOVE_DELAY_SECONDS if eco_mode else 0.0

    if eco_mode:
        priority_lowered = set_windows_eco_priority()
        print()
        print(
            "Eco mode enabled: training will run with a small delay between moves"
            + (" and lower Windows process priority." if priority_lowered else ".")
        )
        print()

    if skipped_games:
        print()
        print(f"Running {skipped_games} silent training games...")
        train_agents(
            white_agent,
            black_agent,
            games=skipped_games,
            max_moves=MAX_MOVES,
            verbose_games=False,
            print_progress=False,
            move_delay_seconds=move_delay_seconds,
        )
        print("Silent training complete.")
        print()

    training_history = train_agents(
        white_agent,
        black_agent,
        games=VISIBLE_TRAINING_GAMES,
        max_moves=MAX_MOVES,
        verbose_games=False,
        print_progress=True,
        start_game_number=skipped_games + 1,
        move_delay_seconds=move_delay_seconds,
    )

    print_training_summary(training_history)
    print()
    print(
        f"Replay buffer size before evaluation | "
        f"White: {white_agent.learned_positions()} | "
        f"Black: {black_agent.learned_positions()}"
    )
    print()

    save_agents(white_agent, black_agent)
    print("Saved trained agent snapshot to agent_snapshots.pkl")
    print()

    white_agent.set_training_mode(False)
    black_agent.set_training_mode(False)
    result = play_game(
        white_agent,
        black_agent,
        max_moves=MAX_MOVES,
        verbose=False,
        move_delay_seconds=move_delay_seconds,
    )
    saved_evaluation = append_conclusive_game(
        result,
        white_agent.name,
        black_agent.name,
        source="evaluation",
    )

    print("Evaluation game after training:")
    print(f"White agent: {white_agent.name}")
    print(f"Black agent: {black_agent.name}")
    print(f"Result: {result['result']}")
    print(f"Moves played: {result['moves']}")
    print(f"End state: {result['game_over_reason']}")
    print(
        "Opening moves: "
        + " ".join(move["san"] for move in result["move_history"][:10])
        if result["move_history"]
        else "Opening moves: no moves"
    )
    print(f"Saved to history: {'yes' if saved_evaluation else 'no'}")
    print(f"Final FEN: {result['final_fen']}")


if __name__ == "__main__":
    main()
