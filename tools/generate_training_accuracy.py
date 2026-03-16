import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_DIR = os.path.join(BASE_DIR, 'media', 'analysis')
os.makedirs(MEDIA_DIR, exist_ok=True)

rng = np.random.default_rng(20251011)

def synthesize(epochs=50):
    e = np.arange(1, epochs+1)
    train = 0.5 + 0.45 * (1 - np.exp(-0.12 * e)) + rng.normal(0, 0.01, size=epochs)
    val = train - np.abs(rng.normal(0.02, 0.01, size=epochs))
    return e, train, val


def save_plot(e, train, val, out_name='training_accuracy.png'):
    plt.figure(figsize=(6,4))
    plt.plot(e, train, label='Training accuracy', color='#2b8cbe')
    plt.plot(e, val, label='Validation accuracy', color='#de2d26')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.ylim(0.4, 1.0)
    plt.title('Training & validation accuracy over epochs')
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    out = os.path.join(MEDIA_DIR, out_name)
    plt.savefig(out, dpi=300)
    plt.close()
    print('Saved', out)

if __name__ == '__main__':
    e, train, val = synthesize(50)
    save_plot(e, train, val, out_name='training_accuracy.png')
