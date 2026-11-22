# Traffic Sign Processing Laboratory

## Overview
A complete redesign of the Traffic Sign Processing Laboratory with an improved multi-page UI featuring:

- Dataset folder setup with class detection (0-4) and thumbnail caching
- Image selector for subset selection (no whole-folder runs)
- Pipeline builder with explicit IN/OUT port visualization
- Batch test-running with compact image grid view
- Final-output vs original input comparison with slider
- Configurable parameters in UI
- Complete experiment history with A/B comparison and Feature Explorer

## Quick Start
1. Load a dataset folder from `/Training Set` or browse locally
2. Select images to process
3. Design pipeline using the catalog on the Design page
4. Run selected images using "Run selected" button
5. View results in the Run page with detailed step-by-step timeline
6. Compare results with original images using the comparison viewer

## Key Features
- **Dataset Management**: Safe folder access with class-based indexing and thumbnail caching
- **Image Selection**: Only selected images are processed (no "run all" functionality)
- **Pipeline Builder**: Visual builder showing inputs and outputs for each block
- **Results Viewer**: Grid view with individual image cards showing status and step count
- **Comparison Viewer**: Side-by-side slider comparing final output with original input
- **Feature Explorer**: Vector slices, statistics, histograms and feature downloads
- **History**: Open previous experiments, compare stages, explore features

## Technologies
- **Frontend**: Vanilla ES modules (no build step), responsive design
- **Backend**: Flask with modern API endpoints
- **Storage**: Local filesystem with JSON-based state management
- **Language**: Python 3.14.3, Flask 3.1.3

## Files
- `dataset.py`: Dataset management and indexing
- `engine.py`: Execution engine with final/outputs metadata
- `app.py`: Flask routes and error handlers
- `index.html`: Complete app shell
- `static/js/`: JavaScript modules for UI functionality
- `static/css/style.css`: Complete design system

## License
MIT License