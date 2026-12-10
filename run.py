"""Main same-generation conditional-transfer entry point."""
import os
# Anaconda base ships Intel OpenMP twice (torch/lib and Library/bin).
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

from conditional_transfer.cli import main


if __name__ == "__main__":
    main()
