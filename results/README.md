# Experimental results

Figures are extracted unchanged from saved notebook outputs. Tables transcribe saved aggregate results (not fresh inference). Logs are extracted saved outputs, including warnings and incomplete runs; personal Drive paths and author name are omitted. Figure provenance is in `tables/figure_sources.csv`. Restoration tables: notebook 02 cells 41, 55–56; detection and statistics: notebook 03 cells 46 and 53; extended status: notebook 04 cells 9, 13–14 (zero-based).

Test A: 58 pairs. Detection metrics are proxies against clean-image YOLO predictions, not human annotations. Statistical tests are not significant at 0.05. Test B restoration/evaluation is incomplete; no final Test B metrics are claimed. Best/worst restoration figure is based on PSNR change, not necessarily outright failure.

## Checkpoint links
- DeRaindrop pretrained generator: https://github.com/rui1996/DeRaindrop (weights/gen.pkl).
- YOLOv8n pretrained weights: https://github.com/ultralytics/ultralytics (yolov8n.pt).
No checkpoint or dataset archive included. Links are taken from project documentation and were not tested here. Qualitative figures contain dataset examples; verify redistribution permission before public upload.
