import random
from abc import ABC, abstractmethod
from collections import deque

import chess
import numpy as np


def relu(values):
    return np.maximum(values, 0.0)


def relu_derivative(values):
    return (values > 0.0).astype(np.float32)


class DenseNetwork:
    def __init__(self, input_size, hidden_sizes, output_size=1, seed=7):
        rng = np.random.default_rng(seed)
        layer_sizes = [input_size, *hidden_sizes, output_size]
        self.weights = []
        self.biases = []

        for in_size, out_size in zip(layer_sizes[:-1], layer_sizes[1:]):
            limit = np.sqrt(2.0 / in_size)
            self.weights.append(
                rng.normal(0.0, limit, size=(in_size, out_size)).astype(np.float32)
            )
            self.biases.append(np.zeros((1, out_size), dtype=np.float32))

    def forward(self, inputs):
        activations = [inputs.astype(np.float32)]
        pre_activations = []
        current = activations[0]

        for layer_index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            z_values = current @ weight + bias
            pre_activations.append(z_values)
            if layer_index < len(self.weights) - 1:
                current = relu(z_values)
            else:
                current = z_values
            activations.append(current)

        return activations, pre_activations

    def predict(self, inputs):
        activations, _ = self.forward(inputs)
        return activations[-1]

    def train_batch(self, inputs, targets, learning_rate):
        batch_inputs = inputs.astype(np.float32)
        batch_targets = targets.astype(np.float32).reshape(-1, 1)
        activations, pre_activations = self.forward(batch_inputs)
        predictions = activations[-1]
        batch_size = max(1, batch_inputs.shape[0])

        delta = (2.0 / batch_size) * (predictions - batch_targets)

        for layer_index in reversed(range(len(self.weights))):
            previous_activation = activations[layer_index]
            weight_gradient = previous_activation.T @ delta
            bias_gradient = np.sum(delta, axis=0, keepdims=True)

            if layer_index > 0:
                propagated = delta @ self.weights[layer_index].T
                delta = propagated * relu_derivative(pre_activations[layer_index - 1])

            self.weights[layer_index] -= learning_rate * weight_gradient
            self.biases[layer_index] -= learning_rate * bias_gradient

        return float(np.mean((predictions - batch_targets) ** 2))

    def copy_from(self, other_network):
        self.weights = [weight.copy() for weight in other_network.weights]
        self.biases = [bias.copy() for bias in other_network.biases]

    def parameter_count(self):
        total = 0
        for weight, bias in zip(self.weights, self.biases):
            total += weight.size + bias.size
        return total


class ChessAgent(ABC):
    def __init__(self, color, name):
        self.color = color
        self.name = name
        self.games_played = 0
        self.wins = 0
        self.draws = 0
        self.losses = 0

    @abstractmethod
    def choose_move(self, board):
        raise NotImplementedError

    def start_game(self):
        return None

    def begin_turn(self, board):
        return None

    def learn_from_game(self, final_reward, final_board):
        return None

    def record_game_result(self, result):
        self.games_played += 1

        if result == "1/2-1/2":
            self.draws += 1
            return

        if result == "1-0":
            if self.color == chess.WHITE:
                self.wins += 1
            else:
                self.losses += 1
            return

        if result == "0-1":
            if self.color == chess.BLACK:
                self.wins += 1
            else:
                self.losses += 1
            return

        self.draws += 1

    def win_rate(self):
        return (self.wins / self.games_played * 100.0) if self.games_played else 0.0

    def draw_rate(self):
        return (self.draws / self.games_played * 100.0) if self.games_played else 0.0

    def loss_rate(self):
        return (self.losses / self.games_played * 100.0) if self.games_played else 0.0


class RandomAgent(ChessAgent):
    def choose_move(self, board):
        legal_moves = list(board.legal_moves)
        return random.choice(legal_moves) if legal_moves else None


class MaterialAgent(ChessAgent):
    PIECE_VALUES = {
        chess.PAWN: 1,
        chess.KNIGHT: 3,
        chess.BISHOP: 3,
        chess.ROOK: 5,
        chess.QUEEN: 9,
        chess.KING: 0,
    }

    def choose_move(self, board):
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None

        best_move = None
        best_score = None

        for move in legal_moves:
            board.push(move)
            score = self.evaluate_board(board)
            board.pop()

            if best_score is None or score > best_score:
                best_score = score
                best_move = move

        return best_move

    def evaluate_board(self, board):
        score = 0

        for piece_type, value in self.PIECE_VALUES.items():
            white_count = len(board.pieces(piece_type, chess.WHITE))
            black_count = len(board.pieces(piece_type, chess.BLACK))
            score += value * (white_count - black_count)

        return score if self.color == chess.WHITE else -score


class DQNAgent(ChessAgent):
    BOARD_FEATURES = 12 * 64 + 5
    MOVE_FEATURES = 64 + 64 + 5

    def __init__(
        self,
        color,
        name,
        learning_rate=0.001,
        discount_factor=0.99,
        exploration_rate=0.25,
        exploration_decay=0.995,
        min_exploration_rate=0.05,
        hidden_sizes=(128, 64),
        replay_buffer_size=5000,
        batch_size=32,
        target_sync_interval=25,
    ):
        super().__init__(color, name)
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.exploration_decay = exploration_decay
        self.min_exploration_rate = min_exploration_rate
        self.hidden_sizes = tuple(hidden_sizes)
        self.batch_size = batch_size
        self.target_sync_interval = target_sync_interval
        self.replay_buffer_size = replay_buffer_size
        self._ensure_runtime_state()

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._ensure_runtime_state()

    def _ensure_runtime_state(self):
        if not hasattr(self, "hidden_sizes"):
            self.hidden_sizes = (128, 64)
        else:
            self.hidden_sizes = tuple(self.hidden_sizes)

        if not hasattr(self, "batch_size"):
            self.batch_size = 32
        if not hasattr(self, "target_sync_interval"):
            self.target_sync_interval = 25
        if not hasattr(self, "replay_buffer_size"):
            self.replay_buffer_size = 5000
        if not hasattr(self, "training_steps"):
            self.training_steps = 0
        if not hasattr(self, "last_loss"):
            self.last_loss = None
        if not hasattr(self, "training_enabled"):
            self.training_enabled = True
        if not hasattr(self, "pending_transition"):
            self.pending_transition = None

        self.input_size = self.BOARD_FEATURES + self.MOVE_FEATURES

        if not hasattr(self, "online_network") or not isinstance(self.online_network, DenseNetwork):
            self.online_network = DenseNetwork(self.input_size, list(self.hidden_sizes))
        if not hasattr(self, "target_network") or not isinstance(self.target_network, DenseNetwork):
            self.target_network = DenseNetwork(self.input_size, list(self.hidden_sizes))
            self.target_network.copy_from(self.online_network)

        existing_replay = getattr(self, "replay_buffer", None)
        if not isinstance(existing_replay, deque):
            self.replay_buffer = deque(maxlen=self.replay_buffer_size)
        else:
            self.replay_buffer = deque(existing_replay, maxlen=self.replay_buffer_size)

    def start_game(self):
        self.pending_transition = None

    def choose_move(self, board):
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None

        state_vector = self.encode_board(board)

        if self.training_enabled and random.random() < self.exploration_rate:
            chosen_move = random.choice(legal_moves)
        else:
            chosen_move = self.get_best_move(state_vector, legal_moves)

        self.pending_transition = {
            "state": state_vector,
            "move_features": self.encode_move(chosen_move),
        }
        return chosen_move

    def begin_turn(self, board):
        if self.pending_transition is None:
            return

        transition = {
            "state": self.pending_transition["state"],
            "move_features": self.pending_transition["move_features"],
            "reward": 0.0,
            "next_board": self.encode_board(board),
            "next_moves": self.encode_legal_moves(board),
            "done": False,
        }
        self.replay_buffer.append(transition)
        self.pending_transition = None
        self.train_from_replay()

    def learn_from_game(self, final_reward, final_board):
        if self.pending_transition is not None:
            terminal_transition = {
                "state": self.pending_transition["state"],
                "move_features": self.pending_transition["move_features"],
                "reward": final_reward,
                "next_board": self.encode_board(final_board),
                "next_moves": np.zeros((0, self.MOVE_FEATURES), dtype=np.float32),
                "done": True,
            }
            self.replay_buffer.append(terminal_transition)
            self.pending_transition = None

        if self.training_enabled:
            for _ in range(2):
                self.train_from_replay()

        self.exploration_rate = max(
            self.min_exploration_rate,
            self.exploration_rate * self.exploration_decay,
        )

    def set_training_mode(self, enabled):
        self.training_enabled = enabled
        if not enabled:
            self.exploration_rate = 0.0

    def encode_board(self, board):
        features = np.zeros(self.BOARD_FEATURES, dtype=np.float32)
        piece_order = [
            (chess.WHITE, chess.PAWN),
            (chess.WHITE, chess.KNIGHT),
            (chess.WHITE, chess.BISHOP),
            (chess.WHITE, chess.ROOK),
            (chess.WHITE, chess.QUEEN),
            (chess.WHITE, chess.KING),
            (chess.BLACK, chess.PAWN),
            (chess.BLACK, chess.KNIGHT),
            (chess.BLACK, chess.BISHOP),
            (chess.BLACK, chess.ROOK),
            (chess.BLACK, chess.QUEEN),
            (chess.BLACK, chess.KING),
        ]

        for plane_index, (color, piece_type) in enumerate(piece_order):
            for square in board.pieces(piece_type, color):
                features[plane_index * 64 + square] = 1.0

        offset = 12 * 64
        features[offset] = 1.0 if board.turn == self.color else 0.0
        features[offset + 1] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
        features[offset + 2] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
        features[offset + 3] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
        features[offset + 4] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
        return features

    def encode_move(self, move):
        features = np.zeros(self.MOVE_FEATURES, dtype=np.float32)
        features[move.from_square] = 1.0
        features[64 + move.to_square] = 1.0

        promotion_index = {
            None: 0,
            chess.KNIGHT: 1,
            chess.BISHOP: 2,
            chess.ROOK: 3,
            chess.QUEEN: 4,
        }
        features[128 + promotion_index.get(move.promotion, 0)] = 1.0
        return features

    def encode_legal_moves(self, board):
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return np.zeros((0, self.MOVE_FEATURES), dtype=np.float32)

        return np.vstack([self.encode_move(move) for move in legal_moves]).astype(np.float32)

    def combine_features(self, state_vectors, move_vectors):
        return np.concatenate([state_vectors, move_vectors], axis=1).astype(np.float32)

    def score_moves(self, state_vector, legal_moves):
        move_vectors = np.vstack([self.encode_move(move) for move in legal_moves]).astype(np.float32)
        state_matrix = np.repeat(state_vector.reshape(1, -1), len(legal_moves), axis=0)
        inputs = self.combine_features(state_matrix, move_vectors)
        scores = self.online_network.predict(inputs).reshape(-1)
        return scores

    def get_best_move(self, state_vector, legal_moves):
        scores = self.score_moves(state_vector, legal_moves)
        best_score = np.max(scores)
        best_indices = np.flatnonzero(np.isclose(scores, best_score))
        chosen_index = int(random.choice(best_indices.tolist()))
        return legal_moves[chosen_index]

    def max_next_q_value(self, next_board_vector, next_move_vectors):
        if next_move_vectors.shape[0] == 0:
            return 0.0

        next_states = np.repeat(next_board_vector.reshape(1, -1), next_move_vectors.shape[0], axis=0)
        next_inputs = self.combine_features(next_states, next_move_vectors)
        next_values = self.target_network.predict(next_inputs).reshape(-1)
        return float(np.max(next_values))

    def train_from_replay(self):
        if not self.training_enabled or len(self.replay_buffer) < self.batch_size:
            return

        batch = random.sample(self.replay_buffer, self.batch_size)
        inputs = []
        targets = []

        for transition in batch:
            current_input = np.concatenate(
                [transition["state"], transition["move_features"]]
            ).astype(np.float32)
            target_value = transition["reward"]

            if not transition["done"]:
                target_value += self.discount_factor * self.max_next_q_value(
                    transition["next_board"],
                    transition["next_moves"],
                )

            inputs.append(current_input)
            targets.append(target_value)

        input_batch = np.vstack(inputs).astype(np.float32)
        target_batch = np.array(targets, dtype=np.float32)
        self.last_loss = self.online_network.train_batch(
            input_batch,
            target_batch,
            self.learning_rate,
        )
        self.training_steps += 1

        if self.training_steps % self.target_sync_interval == 0:
            self.target_network.copy_from(self.online_network)

    def learned_positions(self):
        return len(self.replay_buffer)

    def network_parameter_count(self):
        return self.online_network.parameter_count()


ReinforcementAgent = DQNAgent
