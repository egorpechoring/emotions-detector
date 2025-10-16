import argparse, matplotlib.pyplot as plt
from common import load_history, LEARNING_CURVES_PNG

def main(args):
    hist = load_history()
    plt.figure()
    plt.plot(hist["loss"], label="train_loss"); plt.plot(hist["val_loss"], label="val_loss")
    plt.legend(); plt.tight_layout(); plt.savefig(LEARNING_CURVES_PNG.replace(".png","_loss.png"))
    plt.figure()
    plt.plot(hist["accuracy"], label="train_acc"); plt.plot(hist["val_accuracy"], label="val_acc")
    plt.legend(); plt.tight_layout(); plt.savefig(LEARNING_CURVES_PNG)

if __name__ == "__main__":
    _ = argparse.ArgumentParser().parse_args()
    main(_)
