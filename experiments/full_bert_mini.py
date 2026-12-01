"""Standalone full_bert_mini experiment entry point."""
from experiments.cli import direct
from experiments.recent_baselines import run

if __name__=='__main__': raise SystemExit(direct('full_bert_mini'))
