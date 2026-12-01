"""Standalone skipgpt experiment entry point."""
from experiments.cli import direct
from experiments.adaptive_baselines import run

if __name__=='__main__': raise SystemExit(direct('skipgpt'))
