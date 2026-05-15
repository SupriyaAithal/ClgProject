# logging_setup.py
import logging
from logging.handlers import RotatingFileHandler
import os

def setup_logging(app):
    # Setup general logging
    if not os.path.exists('logs'):
        os.makedirs('logs')
    general_handler = RotatingFileHandler('logs/flask.log', maxBytes=10000, backupCount=1)
    general_handler.setLevel(logging.DEBUG)
    general_handler.setFormatter(logging.Formatter(
        '%(asctime)s %(levelname)s: %(message)s'
    ))
    app.logger.addHandler(general_handler)
    app.logger.setLevel(logging.DEBUG)

    # Setup error logging
    error_handler = RotatingFileHandler('logs/error.log', maxBytes=10000, backupCount=1)
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(logging.Formatter(
        '%(asctime)s %(levelname)s: %(message)s'
    ))
    error_logger = logging.getLogger('error_logger')
    error_logger.addHandler(error_handler)
    error_logger.setLevel(logging.ERROR)

    # Setup LLM input-output logging
    llm_io_handler = RotatingFileHandler('logs/llm_input_output.log', maxBytes=10000, backupCount=1)
    llm_io_handler.setLevel(logging.INFO)
    llm_io_handler.setFormatter(logging.Formatter(
        '%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]'
    ))
    llm_io_logger = logging.getLogger('llm_io_logger')
    llm_io_logger.addHandler(llm_io_handler)
    llm_io_logger.setLevel(logging.INFO)
            

    return error_logger, llm_io_logger