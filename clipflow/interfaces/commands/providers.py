"""Construct command providers with the shared finite-positive timeout policy."""

import math
from argparse import Namespace

from clipflow.bootstrap import create_director_provider
from clipflow.contracts.inference import DirectorModel


def create_provider(args: Namespace) -> DirectorModel:
    """Validate timeout before construction and preserve the provider default when absent."""
    if args.request_timeout is not None and (
        not math.isfinite(args.request_timeout) or args.request_timeout <= 0
    ):
        raise ValueError("Request timeout must be positive and finite")
    provider = create_director_provider(args.director_provider, api_key=args.api_key, model=args.model)
    if args.request_timeout is not None:
        provider.timeout_seconds = args.request_timeout
    return provider
