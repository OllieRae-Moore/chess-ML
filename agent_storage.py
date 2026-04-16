import os
import pickle


SNAPSHOT_PATH = "agent_snapshots.pkl"


def save_agents(white_agent, black_agent, path=SNAPSHOT_PATH):
    with open(path, "wb") as snapshot_file:
        pickle.dump(
            {
                "white_agent": white_agent,
                "black_agent": black_agent,
            },
            snapshot_file,
        )


def load_agents(path=SNAPSHOT_PATH):
    if not os.path.exists(path):
        return None, None

    try:
        with open(path, "rb") as snapshot_file:
            snapshot = pickle.load(snapshot_file)
    except Exception:
        return None, None

    return snapshot["white_agent"], snapshot["black_agent"]
