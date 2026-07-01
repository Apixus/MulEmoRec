import argparse

from src.train.train import Trainer


def run_training(args: argparse.Namespace, exp_id: int):
    trainer = Trainer(args, exp_id)
    return trainer.train()
