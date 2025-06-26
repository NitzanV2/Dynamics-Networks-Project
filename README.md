# Dynamics-Networks-Project
A repository for the final project in course - 67562 Dynamics, Networks and Computation.

## Generating Parameter Sweep Plots

To generate the parameter sweep plots for your simulation:

1. **Lexicon Size Sweep Plot**
   - In `config.py`, set:
     ```python
     INIT_FUNCTION_NUMBER = 1
     ```
   - Run:
     ```bash
     python tests.py
     ```
   - This will generate `plots/fitness_vs_lexicon_size.png`.

2. **Sharpness Sweep Plot**
   - In `config.py`, set:
     ```python
     INIT_FUNCTION_NUMBER = 2
     ```
   - Run:
     ```bash
     python tests.py
     ```
   - This will generate `plots/sharpness_sweep.png`.

Repeat as needed for other configurations.
