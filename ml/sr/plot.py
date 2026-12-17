"""Render the recorded SR training history using Matplotlib."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ml.gan.contract import ROOT


def main():
    run=ROOT/'artifacts/checkpoints/phase8-sr'
    rows=[json.loads(path.read_text()) for path in sorted(run.glob('metrics-*.json'))]
    if not rows:raise ValueError('No training metrics')
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    ax.plot([x['epoch'] for x in rows],[x['train_mae'] for x in rows],label='Training MAE')
    ax.plot([x['epoch'] for x in rows],[x['validation_mae'] for x in rows],label='Tuning MAE')
    ax.set(xlabel='Epoch',ylabel='Mean absolute error (0–1)',title='2× super-resolution reconstruction');ax.grid(alpha=.25);ax.legend()
    out=ROOT/'artifacts/generated/phase8-sr/training-curve.png';out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=160);print(out)


if __name__=='__main__':main()
