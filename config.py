import chess

from agents import DQNAgent, MaterialAgent, RandomAgent


def create_default_agents():
    white_agent = DQNAgent(chess.WHITE, "White DQN Agent")
    black_agent = DQNAgent(chess.BLACK, "Black DQN Agent")
    return white_agent, black_agent


def create_material_agents():
    white_agent = MaterialAgent(chess.WHITE, "White AI")
    black_agent = MaterialAgent(chess.BLACK, "Black AI")
    return white_agent, black_agent


def create_sample_agents():
    white_agent = MaterialAgent(chess.WHITE, "White AI")
    black_agent = RandomAgent(chess.BLACK, "Black AI")
    return white_agent, black_agent
