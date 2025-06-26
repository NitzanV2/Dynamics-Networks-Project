import matplotlib
matplotlib.use('Agg')
import numpy as np
import utils
from simulation import LanguageEvolutionSimulation
import encoder_strategies
import config
import simulation_plots


def test_example_language_strategy_0():
    """
    Test and display an example language with strategy 0 (random encoder).
    Also saves unique figures for this test.
    """
    sim = LanguageEvolutionSimulation()
    num_meanings = sim.env.num_meanings
    lexicon_size = sim.population[0].lexicon_size
    encoder = encoder_strategies.get_encoder_by_strategy(0, num_meanings, lexicon_size)
    print(f"Example Language (Strategy 0 - Random) - Lexicon Size: {lexicon_size}")
    print("Encoding matrix (q(w|m)), shape:", encoder.shape)
    print(encoder)
    # Visualize the encoding matrix
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 6))
        im = plt.imshow(encoder, aspect='auto', cmap='viridis')
        plt.colorbar(im, label='q(w|m)')
        plt.xlabel('Word Index (w)')
        plt.ylabel('Meaning Index (m)')
        plt.title('Encoding Matrix q(w|m) - Strategy 0')
        plt.tight_layout()
        plt.savefig("plots/encoding_matrix_strategy_0.png")
        print("Encoding matrix plot saved as plots/encoding_matrix_strategy_0.png")
        # Plot the distribution of meanings assigned to each word
        most_probable_words = np.argmax(encoder, axis=1)
        word_counts = np.bincount(most_probable_words, minlength=lexicon_size)
        plt.figure(figsize=(8, 4))
        plt.bar(np.arange(lexicon_size), word_counts)
        plt.xlabel('Word Index (w)')
        plt.ylabel('Number of Meanings Assigned')
        plt.title('Distribution of Meanings Assigned to Each Word - Strategy 0')
        plt.tight_layout()
        plt.savefig("plots/word_distribution_strategy_0.png")
        print("Word distribution plot saved as plots/word_distribution_strategy_0.png")
    except ImportError:
        print("matplotlib is not installed. Skipping matrix visualization.")
    cognitive_source = sim.env.cognitive_source
    meaning_space = sim.env.meaning_space
    sigma = sim.env.sigma
    I_MU = utils.compute_I_MU(cognitive_source, meaning_space, sigma)
    beta = config.BETA
    complexity = utils.calculate_complexity(encoder, cognitive_source)
    accuracy, expected_distortion = utils.calculate_accuracy(encoder, cognitive_source, meaning_space, sigma, I_MU)
    fitness = utils.calculate_fitness(encoder, cognitive_source, meaning_space, sigma, beta)
    print(f"Complexity (I(M;W)): {complexity:.4f} bits")
    print(f"Accuracy (Iq(W;U)): {accuracy:.4f} bits")
    print(f"Expected distortion: {expected_distortion:.4f}")
    print(f"Fitness: {float(fitness):.4f}")


def test_example_language_strategy_1():
    """
    Test and display an example language with strategy 1 (clustered encoder).
    Also saves unique figures for this test.
    """
    sim = LanguageEvolutionSimulation()
    num_meanings = sim.env.num_meanings
    lexicon_size = sim.population[0].lexicon_size
    sharpness = random_sharpness = np.random.uniform(*config.CLUSTERED_SHARPNESS_RANGE)
    encoder = encoder_strategies.get_encoder_by_strategy(1, num_meanings, lexicon_size, meaning_space=sim.env.meaning_space, sharpness=sharpness)
    print(f"Example Language (Strategy 1 - Clustered) - Lexicon Size: {lexicon_size}, Sharpness: {sharpness:.2f}")
    print("Encoding matrix (q(w|m)), shape:", encoder.shape)
    print(encoder)
    # Visualize the encoding matrix
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 6))
        im = plt.imshow(encoder, aspect='auto', cmap='viridis')
        plt.colorbar(im, label='q(w|m)')
        plt.xlabel('Word Index (w)')
        plt.ylabel('Meaning Index (m)')
        plt.title('Encoding Matrix q(w|m) - Strategy 1')
        plt.tight_layout()
        plt.savefig("plots/encoding_matrix_strategy_1.png")
        print("Encoding matrix plot saved as plots/encoding_matrix_strategy_1.png")
        # Plot the distribution of meanings assigned to each word
        most_probable_words = np.argmax(encoder, axis=1)
        word_counts = np.bincount(most_probable_words, minlength=lexicon_size)
        plt.figure(figsize=(8, 4))
        plt.bar(np.arange(lexicon_size), word_counts)
        plt.xlabel('Word Index (w)')
        plt.ylabel('Number of Meanings Assigned')
        plt.title('Distribution of Meanings Assigned to Each Word - Strategy 1')
        plt.tight_layout()
        plt.savefig("plots/word_distribution_strategy_1.png")
        print("Word distribution plot saved as plots/word_distribution_strategy_1.png")
    except ImportError:
        print("matplotlib is not installed. Skipping matrix visualization.")
    cognitive_source = sim.env.cognitive_source
    meaning_space = sim.env.meaning_space
    sigma = sim.env.sigma
    I_MU = utils.compute_I_MU(cognitive_source, meaning_space, sigma)
    beta = config.BETA
    complexity = utils.calculate_complexity(encoder, cognitive_source)
    accuracy, expected_distortion = utils.calculate_accuracy(encoder, cognitive_source, meaning_space, sigma, I_MU)
    fitness = utils.calculate_fitness(encoder, cognitive_source, meaning_space, sigma, beta)
    print(f"Complexity (I(M;W)): {complexity:.4f} bits")
    print(f"Accuracy (Iq(W;U)): {accuracy:.4f} bits")
    print(f"Expected distortion: {expected_distortion:.4f}")
    print(f"Fitness: {float(fitness):.4f}")


def _get_language_report_test(lang, idx, fitness=None, accuracy=None, complexity=None, proportion=None):
    s = f"  Language {idx:2d}: "
    if proportion is not None:
        s += f"Proportion = {proportion:.4%} | "
    s += f"Strategy: {getattr(lang, 'strategy', '?')} | Lexicon Size: {getattr(lang, 'lexicon_size', '?')}"
    if getattr(lang, 'strategy', None) == 1 and hasattr(lang, 'strategy_params'):
        sharpness = lang.strategy_params.get('sharpness', None)
        if sharpness is not None:
            s += f" | Sharpness: {sharpness:.2f}"
    if fitness is not None:
        s += f" | Fitness: {float(fitness):.4f}"
    if accuracy is not None:
        s += f" | Accuracy: {accuracy:.4f}"
    if complexity is not None:
        s += f" | Complexity: {complexity:.4f}"
    return s


def test_initial_population_complexity_accuracy():
    """
    Prints the complexity and accuracy of every language at the beginning of the simulation, including strategy and parameters.
    Also plots the fitness for each language in the initial population.
    """
    sim = LanguageEvolutionSimulation()
    cognitive_source = sim.env.cognitive_source
    meaning_space = sim.env.meaning_space
    sigma = sim.env.sigma
    I_MU = utils.compute_I_MU(cognitive_source, meaning_space, sigma)
    beta = config.BETA
    print("\nInitial population complexity and accuracy:")
    fitnesses = []
    lexicon_sizes = []
    for i, lang in enumerate(sim.population):
        encoder = lang.encoder
        lexicon_size = lang.lexicon_size
        strategy = getattr(lang, 'strategy', '?')
        sharpness = lang.strategy_params.get('sharpness', None) if hasattr(lang, 'strategy_params') else None
        complexity = utils.calculate_complexity(encoder, cognitive_source)
        accuracy, _ = utils.calculate_accuracy(encoder, cognitive_source, meaning_space, sigma, I_MU)
        fitness = utils.calculate_fitness(encoder, cognitive_source, meaning_space, sigma, beta)
        fitnesses.append(fitness)
        lexicon_sizes.append(lexicon_size)
        print(_get_language_report_test(lang, i, fitness=fitness, accuracy=accuracy, complexity=complexity))
    # Plot fitnesses vs. lexicon size
    try:
        import simulation_plots
        simulation_plots.plot_lexicon_size_sweep(lexicon_sizes, [float(f) for f in fitnesses], metric_name='Fitness', filename='plots/fitness_vs_lexicon_size.png')
    except ImportError:
        print('simulation_plots is not available. Skipping fitness vs. lexicon size plot.')


def test_single_word_language_complexity_accuracy():
    """
    Sanity check: Measures and prints the complexity and informativeness for a language with lexicon size 1 (all meanings map to a single word).
    Also displays all intermediate values in the accuracy calculation.
    """
    sim = LanguageEvolutionSimulation()
    cognitive_source = sim.env.cognitive_source
    meaning_space = sim.env.meaning_space
    sigma = sim.env.sigma
    I_MU = utils.compute_I_MU(cognitive_source, meaning_space, sigma)
    num_meanings = sim.env.num_meanings
    encoder_single_word = np.ones((num_meanings, 1))  # All meanings map to the only word
    encoder_single_word = encoder_single_word / encoder_single_word.sum(axis=1, keepdims=True)  # Normalize
    complexity = utils.calculate_complexity(encoder_single_word, cognitive_source)

    # --- Intermediate values for accuracy ---
    p_m_w = cognitive_source[:, None] * encoder_single_word
    q_w = p_m_w.sum(axis=0)
    p_m_given_w = p_m_w / (q_w + 1e-12)
    m_hat_w = p_m_given_w.T @ meaning_space  # shape (1, D)
    print("\nSanity Check: Single-Word Language (Lexicon Size = 1)")
    print(f"  Complexity = {complexity:.4f}")
    print(f"  Reconstructed meaning (centroid): {m_hat_w[0]}")
    dist_sq = ((meaning_space - m_hat_w[0]) ** 2).sum(axis=1)
    print(f"  Squared distances from each meaning to centroid (first 10): {dist_sq[:10]}")
    expected_distortion = (p_m_w[:, 0] * dist_sq).sum()
    print(f"  Expected distortion: {expected_distortion:.4f}")
    accuracy = I_MU - (expected_distortion / (2 * sigma**2 * np.log(2)))
    print(f"  Accuracy (Iq(W;U)): {accuracy:.4f}")


def test_lexicon_size_sweep_plot():
    """
    Run a simulation with varying_lexicon_kmeans initialization and plot fitness, accuracy, and complexity vs. lexicon size.
    """
    sim = LanguageEvolutionSimulation()
    lexicon_sizes = [lang.lexicon_size for lang in sim.population]
    fitness_values = []
    accuracy_values = []
    complexity_values = []
    for lang in sim.population:
        fitness = utils.calculate_fitness(lang.encoder, sim.env.cognitive_source, sim.env.meaning_space, sim.env.sigma, config.BETA)
        accuracy, _ = utils.calculate_accuracy(lang.encoder, sim.env.cognitive_source, sim.env.meaning_space, sim.env.sigma)
        complexity = utils.calculate_complexity(lang.encoder, sim.env.cognitive_source)
        fitness_values.append(fitness)
        accuracy_values.append(accuracy)
        complexity_values.append(complexity)
    simulation_plots.plot_parameter_sweep(
        lexicon_sizes,
        {'Fitness': fitness_values, 'Accuracy': accuracy_values, 'Complexity': complexity_values},
        xlabel='Lexicon Size',
        title='Metrics vs. Lexicon Size',
        filename='plots/metrics_vs_lexicon_size.png'
    )


def test_sharpness_sweep_plot():
    """
    Run a simulation with varying_sharpness_kmeans_same_lexicon initialization and plot fitness, accuracy, and complexity vs. sharpness.
    """
    sim = LanguageEvolutionSimulation()
    sharpness_values = [lang.strategy_params['sharpness'] for lang in sim.population if lang.strategy == 1]
    fitness_values = []
    accuracy_values = []
    complexity_values = []
    for lang in sim.population:
        if lang.strategy == 1:
            fitness = utils.calculate_fitness(lang.encoder, sim.env.cognitive_source, sim.env.meaning_space, sim.env.sigma, config.BETA)
            accuracy, _ = utils.calculate_accuracy(lang.encoder, sim.env.cognitive_source, sim.env.meaning_space, sim.env.sigma)
            complexity = utils.calculate_complexity(lang.encoder, sim.env.cognitive_source)
            fitness_values.append(fitness)
            accuracy_values.append(accuracy)
            complexity_values.append(complexity)
    simulation_plots.plot_parameter_sweep(
        sharpness_values,
        {'Fitness': fitness_values, 'Accuracy': accuracy_values, 'Complexity': complexity_values},
        xlabel='Sharpness',
        title='Metrics vs. Sharpness',
        filename='plots/metrics_vs_sharpness.png'
    )


if __name__ == "__main__":
    # test_example_language_strategy_0()
    # print("\n" + "-"*60 + "\n")
    # test_example_language_strategy_1()
    # print("\n" + "-"*60 + "\n")
    # test_initial_population_complexity_accuracy()
    # print("\n" + "-"*60 + "\n")
    # test_single_word_language_complexity_accuracy()

    # Uncomment the test you want to run based on your config.INIT_FUNCTION_NUMBER
    if config.INIT_FUNCTION_NUMBER == 1:
        test_lexicon_size_sweep_plot()
    elif config.INIT_FUNCTION_NUMBER == 2:
        test_sharpness_sweep_plot()
    else:
        print("No parameter sweep plot configured for this initialization.") 