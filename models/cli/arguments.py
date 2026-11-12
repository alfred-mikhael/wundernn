"""Shared argument types for command-line entry points."""

import argparse


def positive_int(value):
    """Parse a strictly positive integer for argparse."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number
