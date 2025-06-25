# language_evolution/utils.py

"""
Utility functions for information-theoretic calculations based on Zaslavsky et al.
"""

import numpy as np


def calculate_complexity(encoder_q_w_m, cognitive_source_p_m):
    """
    Calculates the complexity of a lexicon, I(M;W).

    Args:
        encoder_q_w_m (np.ndarray): The language encoder q(w|m), shape (num_meanings, num_words).
        cognitive_source_p_m (np.ndarray): The cognitive source p(m), shape (num_meanings,).

    Returns:
        float: The complexity in bits.
    """
    # Ensure no division by zero or log(0)
    epsilon = 1e-10

    # p(m,w) = p(m) * q(w|m)
    p_m_w = cognitive_source_p_m[:, np.newaxis] * encoder_q_w_m

    # q(w) = sum over m of p(m,w)
    q_w = np.sum(p_m_w, axis=0)

    # I(M;W) = sum_{m,w} p(m,w) * log2( p(m,w) / (p(m)q(w)) )
    # This simplifies to: sum_{m,w} p(m,w) * log2( q(w|m) / q(w) )
    log_term = np.log2(encoder_q_w_m / (q_w + epsilon) + epsilon)

    complexity = np.sum(p_m_w * log_term)

    return complexity


def calculate_accuracy(encoder_q_w_m: np.ndarray,
                       cognitive_source_p_m: np.ndarray,
                       meaning_space: np.ndarray,
                       sigma: float) -> float:
    """
    Compute I(W;U) – the mutual information (in *bits*) between words (W)
    and percepts (U) for isotropic Gaussian meanings with variance σ² I.

    Parameters
    ----------
    encoder_q_w_m : (M, K) ndarray
        Conditional distribution q(w|m) – the language encoder.
    cognitive_source_p_m : (M,) ndarray
        Prior over meanings p(m).
    meaning_space : (M, D) ndarray
        CIElab coordinates of each meaning.
    sigma : float
        Standard deviation (σ) of each Gaussian meaning.

    Returns
    -------
    float
        I(W;U) in bits.  Larger values ⇒ more informative lexicon.
    """
    eps = 1e-12  # to avoid div-by-zero

    # p(m,w) = p(m) q(w|m)
    p_m_w = cognitive_source_p_m[:, None] * encoder_q_w_m

    # q(w) = Σ_m p(m,w)
    q_w = p_m_w.sum(axis=0)

    # p(m|w) = p(m,w) / q(w)
    p_m_given_w = p_m_w / (q_w + eps)

    # m̂_w  = Σ_m p(m|w) m   (reconstructed colour for each word)
    m_hat_w = p_m_given_w.T @ meaning_space                      # shape (K, D)

    # Squared Euclidean distance ‖m – m̂_w‖²  for every (m,w)
    dist_sq = ((meaning_space[:, None, :] - m_hat_w[None, :, :]) ** 2).sum(axis=2)

    # E[‖m – m̂_w‖²] = Σ_{m,w} p(m,w) ‖m – m̂_w‖²
    expected_distortion = (p_m_w * dist_sq).sum()

    # I(W;U) = E[‖m – m̂_w‖²]  /  (2 σ² ln 2)    Zaslavsky et al.
    I_WU_bits = expected_distortion / (2 * sigma**2 * np.log(2))

    return I_WU_bits
def calculate_accuracy_old(encoder_q_w_m, cognitive_source_p_m, meaning_space, sigma):
    """
    Calculates the accuracy of a lexicon, I(W;U).
    This is equivalent to maximizing accuracy by minimizing the expected distortion.
    We'll calculate the negative expected distortion as a proxy for accuracy.

    Args:
        encoder_q_w_m (np.ndarray): The language encoder q(w|m).
        cognitive_source_p_m (np.ndarray): The cognitive source p(m).
        meaning_space (np.ndarray): The coordinates of meanings in CIELAB space.
        sigma (float): The std deviation of Gaussian meanings.

    Returns:
        float: The accuracy (informativeness) in bits.
    """
    epsilon = 1e-10

    # 1. Get p(m|w) using Bayes' rule: p(m|w) = p(m,w) / q(w)
    p_m_w = cognitive_source_p_m[:, np.newaxis] * encoder_q_w_m
    q_w = np.sum(p_m_w, axis=0)
    p_m_given_w = p_m_w / (q_w + epsilon)

    # 2. Calculate the reconstructed meaning for each word, m_hat_w.
    # This is the average of all meanings, weighted by p(m|w).
    m_hat_w = p_m_given_w.T @ meaning_space

    # 3. Calculate the distortion D(m || m_hat_w) for all m and w.
    # For isotropic Gaussians, this is proportional to the squared Euclidean distance.
    # D_kl = ||m - m_hat_w||^2 / (2 * sigma^2)
    # We can use squared Euclidean distance as the core of our distortion measure.
    dist_sq = np.sum((meaning_space[:, np.newaxis, :] - m_hat_w[np.newaxis, :, :]) ** 2, axis=2)

    # 4. Calculate the expected distortion E[D] = sum_{m,w} p(m,w) * D(m||m_hat_w)
    expected_distortion = np.sum(p_m_w * dist_sq)

    # For fitness, we want to MAXIMIZE accuracy, which means MINIMIZING distortion.
    # So we can use the negative distortion in the fitness function.
    # For a true I(W;U) calculation, more steps are needed, but this is a robust proxy.
    return -expected_distortion


def calculate_fitness(encoder, cognitive_source, meaning_space, sigma, beta):
    """
    Calculates the fitness of a language using the IB objective function.
    fitness = beta * Accuracy - Complexity

    Args:
        encoder (np.ndarray): The language encoder q(w|m).
        cognitive_source (np.ndarray): The cognitive source p(m).
        meaning_space (np.ndarray): The coordinates of meanings.
        sigma (float): The std deviation of Gaussian meanings.
        beta (float): The IB trade-off parameter.

    Returns:
        float: The fitness score for the language.
    """
    complexity = calculate_complexity(encoder, cognitive_source)
    accuracy_proxy = calculate_accuracy(encoder, cognitive_source, meaning_space, sigma)

    # The original IB function is to MINIMIZE F = I(M;W) - beta * I(W;U)
    # Our fitness is to MAXIMIZE, so we flip the signs.
    # Fitness = beta * I(W;U) - I(M;W)
    # We use our accuracy_proxy for I(W;U)
    fitness = beta * accuracy_proxy - complexity
    return fitness