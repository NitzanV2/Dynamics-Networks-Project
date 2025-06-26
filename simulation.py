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
import random

class Language:
    """
    Represents a language with its encoder and lexicon size.
    """
    def __init__(self, encoder, lexicon_size):
        self.encoder = encoder  # shape: (num_meanings, lexicon_size)
        self.lexicon_size = lexicon_size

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

        # Default: random lexicon size per language
        # self.population = self._initialize_population(
        #     num_languages=config.POPULATION_SIZE,
        #     num_meanings=self.env.num_meanings,
        #     min_lexicon_size=config.MIN_LEXICON_SIZE,
        #     max_lexicon_size=config.MAX_LEXICON_SIZE
        # )
        self.population = self._initialize_population_increasing_lexicon(
            num_languages=config.POPULATION_SIZE,
            num_meanings=self.env.num_meanings,
            min_lexicon_size=config.MIN_LEXICON_SIZE,
            max_lexicon_size=config.MAX_LEXICON_SIZE
        )
        
        self.proportions = np.full(config.POPULATION_SIZE, 1.0 / config.POPULATION_SIZE)

        print(f"Initialization complete. Simulating {config.POPULATION_SIZE} languages.")

    def _initialize_population(self, num_languages, num_meanings, min_lexicon_size, max_lexicon_size):
        """
        Creates the initial population of languages with random encoders and random lexicon sizes.
        Each language is an instance of the Language class.
        """
        population = []
        for _ in range(num_languages):
            lexicon_size = random.randint(min_lexicon_size, max_lexicon_size)
            encoder = np.random.rand(num_meanings, lexicon_size)
            row_sums = encoder.sum(axis=1)
            encoder = encoder / row_sums[:, np.newaxis]
            population.append(Language(encoder, lexicon_size))
        return population

    def _initialize_population_increasing_lexicon(self, num_languages, num_meanings, min_lexicon_size, max_lexicon_size):
        """
        Creates a population where the first language has min_lexicon_size, the last has max_lexicon_size,
        and all intermediate languages are spaced evenly in lexicon size.
        """
        population = []
        if num_languages == 1:
            lexicon_sizes = [min_lexicon_size]
        else:
            lexicon_sizes = [
                int(round(min_lexicon_size + i * (max_lexicon_size - min_lexicon_size) / (num_languages - 1)))
                for i in range(num_languages)
            ]
        for lexicon_size in lexicon_sizes:
            encoder = np.random.rand(num_meanings, lexicon_size)
            row_sums = encoder.sum(axis=1)
            encoder = encoder / row_sums[:, np.newaxis]
            population.append(Language(encoder, lexicon_size))
        return population

    def run(self):
        """
        Executes the main evolutionary loop for a specified number of generations.
        """
        print("\n--- Starting Evolution ---")
        # Report initial fitness values for all languages
        initial_fitness_scores = [
            utils.calculate_fitness(
                encoder=lang.encoder,
                cognitive_source=self.env.cognitive_source,
                meaning_space=self.env.meaning_space,
                sigma=self.env.sigma,
                beta=config.BETA
            ) for lang in self.population
        ]
        print("Initial fitness values for all languages:")
        for i, (lang, fitness) in enumerate(zip(self.population, initial_fitness_scores)):
            print(f"  Language {i:2d}: Fitness = {fitness:.4f}, Lexicon Size = {lang.lexicon_size}")

        for generation in range(config.NUM_GENERATIONS):
            self._step(generation)

        print("\n--- Simulation Finished ---")
        self._report_final_results()
        # --- Comparison of dominant and lowest proportion languages ---
        # dominant_lang_idx = np.argmax(self.proportions)
        # lowest_lang_idx = np.argmin(self.proportions)
        # dominant_lang = self.population[dominant_lang_idx]
        # lowest_lang = self.population[lowest_lang_idx]
        # dominant_fitness = utils.calculate_fitness(
        #     encoder=dominant_lang.encoder,
        #     cognitive_source=self.env.cognitive_source,
        #     meaning_space=self.env.meaning_space,
        #     sigma=self.env.sigma,
        #     beta=config.BETA
        # )
        # lowest_fitness = utils.calculate_fitness(
        #     encoder=lowest_lang.encoder,
        #     cognitive_source=self.env.cognitive_source,
        #     meaning_space=self.env.meaning_space,
        #     sigma=self.env.sigma,
        #     beta=config.BETA
        # )
        # print("\n--- Dominant vs. Lowest Proportion Language Comparison ---")
        # print(f"Dominant Language #{dominant_lang_idx}: Proportion = {self.proportions[dominant_lang_idx]:.4%}, Fitness = {dominant_fitness:.4f}, Lexicon Size = {dominant_lang.lexicon_size}")
        # print(f"Lowest Proportion Language #{lowest_lang_idx}: Proportion = {self.proportions[lowest_lang_idx]:.4%}, Fitness = {lowest_fitness:.4f}, Lexicon Size = {lowest_lang.lexicon_size}")

    def _step(self, generation):
        """
        Performs a single step of the evolutionary simulation.
        """
        # 1. Calculate the fitness for each language in the population
        fitness_scores = np.array([
            utils.calculate_fitness(
                encoder=lang.encoder,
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
            fitness_scores -= (min_fitness - config.SHIFT_VALUE)  # Shift to be positive using config value

        # Print fitness values for the first 10 generations
        if generation < 10:
            print(f"\nGeneration {generation + 1} fitness values:")
            for i, fitness in enumerate(fitness_scores):
                print(f"  Language {i:2d}: Fitness = {float(fitness):.4f}")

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
        dominant_lang_lexicon_size = self.population[dominant_lang_idx].lexicon_size
        print(
            f"Generation: {generation + 1:5d} | "
            f"Avg Fitness: {avg_fitness:10.4f} | "
            f"Dominant Language: #{dominant_lang_idx:2d} ({dominant_lang_prop:.2%}) | "
            f"Lexicon Size: {dominant_lang_lexicon_size}"
        )

    def _report_final_results(self):
        """Prints the final state of the population after the simulation."""
        dominant_lang_idx = np.argmax(self.proportions)
        print("\nFinal Population Proportions:")
        for i, prop in enumerate(self.proportions):
            print(f"  Language {i:2d}: {prop:.4%} (Lexicon Size: {self.population[i].lexicon_size})")

        print(f"\nThe dominant language is Language #{dominant_lang_idx} (Lexicon Size: {self.population[dominant_lang_idx].lexicon_size}).")
        # Here, you could add code to analyze the winning language's structure.


if __name__ == "__main__":
    # To run the simulation, execute this file from your terminal:
    # python -m language_evolution.simulation

    # Create an instance of the simulation and run it
    sim = LanguageEvolutionSimulation()
    sim.run()