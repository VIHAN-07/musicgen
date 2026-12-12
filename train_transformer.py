"""Compatibility entry point for the historical tiny-fixture Transformer demo.

For research use audit.run_experiment instead; the legacy clean trainer is
not the group-separated benchmark and must not support publication claims.
"""
from train_transformer_clean import main

if __name__ == "__main__":
    main()
