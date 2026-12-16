"""Submits the feature job to Flink.

python -m ccfraud.jobs.submit          # cancel the running job, empty its tables, submit it again
python -m ccfraud.jobs.submit --cancel # cancel the running job
"""

import argparse
import logging

from ccfraud.stores import flink

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cancel", action="store_true", help="only cancel the job")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.cancel:
        flink.cancel()
    else:
        flink.submit()
