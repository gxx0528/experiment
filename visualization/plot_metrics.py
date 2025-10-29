# visualization/plot_metrics.py
import matplotlib.pyplot as plt

def plot_accuracy_curve(history, outfile):
    """
    Plots the global model accuracy over training rounds.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(history['rounds'], history['accuracy'], marker='o', linestyle='-')
    plt.title('Global Model Accuracy vs. Training Rounds')
    plt.xlabel('Training Round')
    plt.ylabel('Global Accuracy (%)')
    plt.grid(True)
    plt.savefig(outfile)
    plt.close()

def plot_loss_curve(history, outfile):
    """
    Plots the global model loss over training rounds.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(history['rounds'], history['loss'], marker='o', linestyle='-', color='r')
    plt.title('Global Model Loss vs. Training Rounds')
    plt.xlabel('Training Round')
    plt.ylabel('Global Loss')
    plt.grid(True)
    plt.savefig(outfile)
    plt.close()
