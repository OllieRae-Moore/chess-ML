import chess

from agent_storage import load_agents
from agents import DQNAgent, MaterialAgent, RandomAgent
from config import create_default_agents


def color_name(color):
    return "White" if color == chess.WHITE else "Black"


def architecture_summary(agent):
    if isinstance(agent, DQNAgent):
        return [
            "Architecture: Deep Q-Network (DQN)",
            f"Network: MLP {agent.input_size} -> {' -> '.join(str(size) for size in agent.hidden_sizes)} -> 1",
            "State representation: 12 piece planes plus turn and castling features",
            "Action representation: one-hot from-square, to-square, and promotion",
            "Policy: epsilon-greedy over neural-network Q estimates",
            "Learning update: replay buffer minibatches with target network bootstrapping",
        ]

    if isinstance(agent, MaterialAgent):
        return [
            "Architecture: Hand-crafted evaluation agent",
            "State representation: current board position",
            "Action representation: legal moves from python-chess",
            "Policy: choose move with best immediate material score",
            "Learning update: none",
        ]

    if isinstance(agent, RandomAgent):
        return [
            "Architecture: Random baseline agent",
            "State representation: current board position",
            "Action representation: legal moves from python-chess",
            "Policy: uniformly random legal move",
            "Learning update: none",
        ]

    return [
        f"Architecture: {agent.__class__.__name__}",
        "State representation: unknown",
        "Action representation: unknown",
        "Policy: unknown",
        "Learning update: unknown",
    ]


def stats_summary(agent):
    stats = [
        f"Name: {agent.name}",
        f"Color: {color_name(agent.color)}",
        f"Class: {agent.__class__.__name__}",
        f"Games played: {agent.games_played}",
        f"W/D/L: {agent.wins}/{agent.draws}/{agent.losses}",
        f"Win rate: {agent.win_rate():.2f}%",
        f"Draw rate: {agent.draw_rate():.2f}%",
        f"Loss rate: {agent.loss_rate():.2f}%",
    ]

    if isinstance(agent, DQNAgent):
        stats.extend(
            [
                f"Learning rate: {agent.learning_rate}",
                f"Discount factor: {agent.discount_factor}",
                f"Exploration rate: {agent.exploration_rate}",
                f"Exploration decay: {agent.exploration_decay}",
                f"Minimum exploration rate: {agent.min_exploration_rate}",
                f"Replay buffer size: {agent.learned_positions()}",
                f"Replay capacity: {agent.replay_buffer.maxlen}",
                f"Batch size: {agent.batch_size}",
                f"Target sync interval: {agent.target_sync_interval}",
                f"Training steps: {agent.training_steps}",
                f"Last loss: {agent.last_loss if agent.last_loss is not None else 'not trained yet'}",
                f"Network parameters: {agent.network_parameter_count()}",
                f"Pending transition: {'yes' if agent.pending_transition else 'no'}",
            ]
        )
    elif isinstance(agent, MaterialAgent):
        piece_values = ", ".join(
            f"{chess.piece_name(piece_type)}={value}"
            for piece_type, value in agent.PIECE_VALUES.items()
        )
        stats.append(f"Piece values: {piece_values}")
    elif isinstance(agent, RandomAgent):
        stats.append("Stored parameters: none")

    return stats


def print_agent_report(agent):
    print("=" * 60)
    print(f"{color_name(agent.color)} Agent Report")
    print("=" * 60)

    for line in stats_summary(agent):
        print(line)

    print()

    for line in architecture_summary(agent):
        print(line)

    print()


def main():
    white_agent, black_agent = load_agents()

    if white_agent is None or black_agent is None:
        white_agent, black_agent = create_default_agents()
        print("No saved snapshot found. Showing the current default agent configuration.")
    else:
        print("Loaded saved agent snapshot from agent_snapshots.pkl")

    print()
    print_agent_report(white_agent)
    print_agent_report(black_agent)


if __name__ == "__main__":
    main()
