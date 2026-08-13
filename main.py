import atexit
import logging

from app import app, engine, _print_banner

logger = logging.getLogger("smart_classroom.main")

if __name__ == "__main__":
    atexit.register(engine.stop)
    _print_banner()
    try:
        app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
    except KeyboardInterrupt:
        logger.info("Interrupted by user, shutting down…")
    finally:
        engine.stop()
