# utils/Logger.py
import json
import numpy as np


class NumpyEncoder(json.JSONEncoder):
    """ Custom encoder for numpy data types """

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, set):
            return list(obj)
        return super(NumpyEncoder, self).default(obj)


class Logger:
    """
    Logs metrics during the training process.
    """

    def __init__(self):
        self.history = {
            'rounds': [],
            'accuracy': [],
            'loss': [],
            'reputations': [],  # List of dicts {client_id: rep}
            'rewards': [],  # List of dicts {client_id: reward}
            'participants': []  # List of sets {client_id, ...}
        }

    def log_round(self, round_num, accuracy, loss, reputations, rewards, participants):
        """
        Logs the metrics for a single round.
        """
        self.history['rounds'].append(round_num)
        self.history['accuracy'].append(accuracy)
        self.history['loss'].append(loss)
        self.history['reputations'].append(reputations)
        self.history['rewards'].append(rewards)
        self.history['participants'].append(participants)

    def save(self, filepath):
        """
        Saves the logged history to a JSON file.
        """
        with open(filepath, 'w') as f:
            json.dump(self.history, f, cls=NumpyEncoder, indent=4)

    def get_history(self):
        """
        Returns the logged history.
        """
        return self.history
