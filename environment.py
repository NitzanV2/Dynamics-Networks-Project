# language_evolution/environment.py

"""
Defines the simulation environment, including the meaning space and cognitive source.
"""

import numpy as np
import pandas as pd
# from FinalProject import config


class Environment:
    """
    Represents the environment of color meanings.
    """

    def __init__(self, cielab_data_path, sigma):
        """
        Initializes the environment by loading color data.

        Args:
            cielab_data_path (str): Path to the CIELAB color data CSV.
            sigma (float): The standard deviation for Gaussian meanings.
        """
        self.cielab_coords = self._load_cielab_coords(cielab_data_path)
        self.num_meanings = len(self.cielab_coords)
        self.sigma = sigma

        # In our model, each meaning m_c is a distribution over colors u.
        # We represent the set of meanings M by their centers in CIELAB space.
        self.meaning_space = self.cielab_coords

        # The cognitive source p(m) defines the probability of needing to
        # communicate each meaning. For simplicity, we start with a uniform source.
        self.cognitive_source = np.full(self.num_meanings, 1 / self.num_meanings)

    def _load_cielab_coords(self, file_path):
        """Loads CIELAB coordinates from a CSV file."""
        try:
            df = pd.read_csv(file_path)
            # Assuming columns are named 'L*', 'a*', 'b*'
            return df[['L*', 'a*', 'b*']].values
        except FileNotFoundError:
            print(f"Error: Data file not found at {file_path}")
            print("Please create a dummy CSV file with 'L*', 'a*', 'b*' columns.")
            # Return a dummy array to allow initialization
            return np.random.rand(330, 3)