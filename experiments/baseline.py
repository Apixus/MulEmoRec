import argparse

from src.eval.eval import Evaluator


def run_baseline(args: argparse.Namespace, exp_id: int):
    evaluator = Evaluator(args, exp_id)
    return evaluator.evaluate()
