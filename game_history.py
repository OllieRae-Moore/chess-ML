import json
import os
from datetime import datetime, timezone


GAME_HISTORY_PATH = "saved_games.json"


def _recover_partial_saved_games(raw_text):
    decoder = json.JSONDecoder()
    games = []
    length = len(raw_text)
    index = 0

    while index < length and raw_text[index].isspace():
        index += 1

    if index >= length or raw_text[index] != "[":
        return []

    index += 1

    while index < length:
        while index < length and raw_text[index].isspace():
            index += 1

        if index >= length:
            break

        if raw_text[index] == "]":
            return games

        try:
            game, next_index = decoder.raw_decode(raw_text, index)
        except json.JSONDecodeError:
            break

        if isinstance(game, dict):
            games.append(game)
        index = next_index

        while index < length and raw_text[index].isspace():
            index += 1

        if index < length and raw_text[index] == ",":
            index += 1

    return games


def load_saved_games(path=GAME_HISTORY_PATH):
    if not os.path.exists(path):
        return []

    try:
        with open(path, "r", encoding="utf-8") as history_file:
            data = json.load(history_file)
    except json.JSONDecodeError:
        try:
            with open(path, "r", encoding="utf-8") as history_file:
                raw_text = history_file.read()
        except OSError:
            return []

        data = _recover_partial_saved_games(raw_text)
    except OSError:
        return []

    return data if isinstance(data, list) else []


def save_saved_games(games, path=GAME_HISTORY_PATH):
    temp_path = f"{path}.tmp"
    with open(temp_path, "w", encoding="utf-8") as history_file:
        json.dump(games, history_file, indent=2)
    os.replace(temp_path, path)


def append_conclusive_game(result, white_name, black_name, source, path=GAME_HISTORY_PATH, game_number=None):
    if result["result"] == "*":
        return False

    games = load_saved_games(path)
    record = {
        "id": len(games) + 1,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "game_number": game_number,
        "white_agent": white_name,
        "black_agent": black_name,
        "result": result["result"],
        "winner": result["winner"],
        "moves": result["moves"],
        "termination": result["game_over_reason"],
        "final_fen": result["final_fen"],
        "move_history": result["move_history"],
    }
    games.append(record)
    save_saved_games(games, path)
    return True
