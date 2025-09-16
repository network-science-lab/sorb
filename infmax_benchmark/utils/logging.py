import logging
import sys

from tqdm import tqdm


class TqdmLoggingHandler(logging.Handler):
    """Handler that sends logs through tqdm.write instead of the normal stream."""

    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg)
        except Exception:
            self.handleError(record)


def add_tqdm_logger():
    logger = logging.getLogger()
    handler = TqdmLoggingHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(handler)


class TqdmStream:
    def write(self, msg):
        msg = msg.strip()
        if msg:  # unik pustych linii
            tqdm.write(msg, file=sys.__stdout__)

    def flush(self):
        pass
