# Chess AI Project

This project runs a chess game where one AI always plays White and another AI always plays Black.

## Files

- `chessai.py`: entry point for running a match
- `agents.py`: AI agent classes
- `game.py`: match runner and move tracking
- `config.py`: easy place to choose which agents play
- `training.py`: reinforcement-learning loop and training reports

## Run

```powershell
python chessai.py
```

To browse saved conclusive games and inspect a move list:

```powershell
python view_saved_games.py
```

## Current AI

The default setup uses:

- White: `DQNAgent`
- Black: `DQNAgent`

`DQNAgent` uses a lightweight neural-network Deep Q-Network approach:

- it encodes the board into piece-plane features plus turn and castling info
- it encodes candidate moves as action features
- it scores legal moves with a small feedforward network
- it trains from replay-buffer minibatches with a target network
- if a game reaches the move cap, it still gets a material-based reward signal
- it prints training progress game by game so you can observe learning

After training, the script runs one evaluation game with exploration turned off.

## Observe training

Each game prints:

- result and winner
- number of moves
- white and black rewards
- opening moves
- each agent's current exploration rate
- how many board positions each agent has learned

## Saved games

Conclusive games are saved automatically to `saved_games.json`.

- training games are saved when they end in `1-0`, `0-1`, or `1/2-1/2`
- evaluation games are saved the same way
- `view_saved_games.py` lets you choose a saved game by id and print its full move list

## Change the matchup

Edit `config.py` if you want to switch back to material or random agents.
