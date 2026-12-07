"""ovroad: open-vocabulary vs classic detection on road and micromobility scenes."""
import os

# Project policy: no Ultralytics analytics from this project, whatever the user's global settings say.
# Must be set before `ultralytics` is imported; every entry point imports `ovroad` first.
os.environ.setdefault("YOLO_OFFLINE", "1")
