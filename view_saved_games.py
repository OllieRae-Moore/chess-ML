from game_history import load_saved_games


def print_game_list(games):
    print("Saved conclusive games")
    print()

    for game in games:
        label = f"{game['id']:03d}"
        source = game["source"]
        game_number = f" game {game['game_number']}" if game["game_number"] is not None else ""
        print(
            f"{label} | {source}{game_number} | "
            f"{game['white_agent']} vs {game['black_agent']} | "
            f"Result {game['result']} | Moves {game['moves']}"
        )


def build_pgn(game):
    headers = [
        ('Event', f"{game['source'].title()} game"),
        ('Site', 'Local'),
        ('Date', game['saved_at_utc'][:10].replace('-', '.')),
        ('Round', str(game['game_number']) if game['game_number'] is not None else '-'),
        ('White', game['white_agent']),
        ('Black', game['black_agent']),
        ('Result', game['result']),
        ('Termination', game['termination']),
    ]

    header_lines = [f'[{name} "{value}"]' for name, value in headers]

    san_moves = [move["san"] for move in game["move_history"]]
    move_text_parts = []

    for index in range(0, len(san_moves), 2):
        move_number = (index // 2) + 1
        white_move = san_moves[index]
        black_move = san_moves[index + 1] if index + 1 < len(san_moves) else None

        if black_move is None:
            move_text_parts.append(f"{move_number}. {white_move}")
        else:
            move_text_parts.append(f"{move_number}. {white_move} {black_move}")

    move_text = " ".join(move_text_parts)
    if move_text:
        move_text = f"{move_text} {game['result']}"
    else:
        move_text = game["result"]

    return "\n".join(header_lines) + "\n\n" + move_text


def print_move_list(game):
    print()
    print(f"Game {game['id']:03d}")
    print(f"Saved at UTC: {game['saved_at_utc']}")
    print(f"Source: {game['source']}")
    if game["game_number"] is not None:
        print(f"Training game number: {game['game_number']}")
    print(f"White: {game['white_agent']}")
    print(f"Black: {game['black_agent']}")
    print(f"Result: {game['result']}")
    print(f"Winner: {game['winner']}")
    print(f"Termination: {game['termination']}")
    print(f"Final FEN: {game['final_fen']}")
    print()
    print("Moves:")

    for move_index, move in enumerate(game["move_history"], start=1):
        print(f"{move_index:03d}. {move['color']} | {move['player']} | {move['san']} | {move['uci']}")

    print()
    print("PGN for chess.com analysis:")
    print()
    print(build_pgn(game))


def main():
    games = load_saved_games()

    if not games:
        print("No conclusive saved games found yet.")
        print("Run python chessai.py until a game ends in a win or draw result.")
        return

    print_game_list(games)
    print()
    selection = input("Enter a game number to view its move list: ").strip()

    if not selection.isdigit():
        print("Please enter a valid numeric game id.")
        return

    game_id = int(selection)
    selected_game = next((game for game in games if game["id"] == game_id), None)

    if selected_game is None:
        print("That game id was not found.")
        return

    print_move_list(selected_game)


if __name__ == "__main__":
    main()
