# language_evolution/simulation.py

"""
Main simulation script for Language Evolution.

This script initializes a population of languages and simulates their evolution
based on the principle of efficient communication, using the Information
Bottleneck (IB) framework for fitness calculation.
"""

import numpy as np
import config
from environment import Environment
import utils


class LanguageEvolutionSimulation:
    """
    Manages the setup and execution of the evolutionary simulation.
    """

    def __init__(self):
        """
        Initializes the simulation environment and the population of languages.
        """
        print("Initializing simulation...")
        self.env = Environment(
            cielab_data_path=config.CIELAB_DATA_PATH,
            sigma=config.SIGMA
        )

        self.population = self._initialize_population(
            num_languages=config.POPULATION_SIZE,
            num_meanings=self.env.num_meanings,
            max_lexicon_size=config.MAX_LEXICON_SIZE
        )

        # Start with equal proportions for each language
        self.proportions = np.full(config.POPULATION_SIZE, 1.0 / config.POPULATION_SIZE)

        print(f"Initialization complete. Simulating {config.POPULATION_SIZE} languages.")

    def _initialize_population(self, num_languages, num_meanings, max_lexicon_size):
        """
        Creates the initial population of languages with random encoders.

        Each language is an "encoder" matrix q(w|m), where each row is a
        probability distribution over words for a given meaning.
        """
        population = []
        for _ in range(num_languages):
            # Generate a random encoder matrix
            encoder = np.random.rand(num_meanings, max_lexicon_size)
            # Normalize each row so that it sums to 1 (a valid probability distribution)
            row_sums = encoder.sum(axis=1)
            encoder = encoder / row_sums[:, np.newaxis]
            population.append(encoder)
        return population

    def run(self):
        """
        Executes the main evolutionary loop for a specified number of generations.
        """
        print("\n--- Starting Evolution ---")
        for generation in range(config.NUM_GENERATIONS):
            self._step(generation)

        print("\n--- Simulation Finished ---")
        self._report_final_results()

    def _step(self, generation):
        """
        Performs a single step of the evolutionary simulation.
        """
        # 1. Calculate the fitness for each language in the population
        fitness_scores = np.array([
            utils.calculate_fitness(
                encoder=lang,
                cognitive_source=self.env.cognitive_source,
                meaning_space=self.env.meaning_space,
                sigma=self.env.sigma,
                beta=config.BETA
            ) for lang in self.population
        ])

        # The replicator equation requires positive fitness values. We shift all
        # scores to ensure they are positive while preserving relative differences.
        min_fitness = np.min(fitness_scores)
        if min_fitness < 0:
            fitness_scores -= (min_fitness - 1e-6)  # Shift to be positive

        # 2. Calculate the average population fitness (phi)
        avg_fitness_phi = np.sum(self.proportions * fitness_scores)

        # 3. Update the population proportions using the replicator equation
        # x_i(t+1) = x_i(t) * f_i / phi
        if avg_fitness_phi > 0:
            self.proportions = self.proportions * fitness_scores / avg_fitness_phi
            # Re-normalize to handle any floating point inaccuracies
            self.proportions /= np.sum(self.proportions)

        # Report progress periodically
        if (generation + 1) % 100 == 0:
            self._report_progress(generation, avg_fitness_phi)

    def _report_progress(self, generation, avg_fitness):
        """Prints a summary of the current state of the simulation."""
        dominant_lang_idx = np.argmax(self.proportions)
        dominant_lang_prop = self.proportions[dominant_lang_idx]

        print(
            f"Generation: {generation + 1:5d} | "
            f"Avg Fitness: {avg_fitness:10.4f} | "
            f"Dominant Language: #{dominant_lang_idx:2d} ({dominant_lang_prop:.2%})"
        )

    def _report_final_results(self):
        """Prints the final state of the population after the simulation."""
        dominant_lang_idx = np.argmax(self.proportions)
        print("\nFinal Population Proportions:")
        for i, prop in enumerate(self.proportions):
            print(f"  Language {i:2d}: {prop:.4%}")

        print(f"\nThe dominant language is Language #{dominant_lang_idx}.")
        # Here, you could add code to analyze the winning language's structure.


if __name__ == "__main__":
    # To run the simulation, execute this file from your terminal:
    # python -m language_evolution.simulation

    # Create an instance of the simulation and run it
    sim = LanguageEvolutionSimulation()
    sim.run()