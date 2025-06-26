import matplotlib.pyplot as plt

def plot_lexicon_size_sweep(lexicon_sizes, metric_values, metric_name='Fitness', filename='plots/lexicon_size_sweep.png'):
    plt.figure()
    plt.plot(lexicon_sizes, metric_values, marker='o')
    plt.xlabel('Lexicon Size')
    plt.ylabel(metric_name)
    plt.title(f'{metric_name} vs. Lexicon Size')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f'Plot saved: {filename}')

def plot_sharpness_sweep(sharpness_values, metric_values, metric_name='Fitness', filename='plots/sharpness_sweep.png'):
    plt.figure()
    plt.plot(sharpness_values, metric_values, marker='o')
    plt.xlabel('Sharpness')
    plt.ylabel(metric_name)
    plt.title(f'{metric_name} vs. Sharpness')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f'Plot saved: {filename}')

def plot_parameter_sweep(x, metrics_dict, xlabel, title, filename):
    """
    Plot multiple metrics (e.g., fitness, accuracy, complexity) vs. a parameter (x).
    metrics_dict: dict of {metric_name: list_of_values}
    """
    plt.figure()
    for metric_name, values in metrics_dict.items():
        plt.plot(x, values, marker='o', label=metric_name)
    plt.xlabel(xlabel)
    plt.ylabel('Value')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f'Plot saved: {filename}') 