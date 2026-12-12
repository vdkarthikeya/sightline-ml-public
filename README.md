# SightLine (Open Projects, ML Team)

Scoring pipeline that picks the best moments from a day of smart-glasses video. Team project through Open Projects (Fall 2026), split into iOS, backend and ML sub-teams.

## Problem

SightLine is a mobile app that connects to a user's Meta Ray-Ban glasses, captures video throughout the day, and outputs a 60-second edited recap at the end of the day. The ML team has to decide which seconds of a whole day deserve to be in that recap.

<p align="center"><img src="assets/schematic.png" alt="Schematic of the scoring pipeline: bars for each 5-second window split into three scores, and 12 picked windows filling a 60-second recap" width="640"></p>

A schematic of the scoring pipeline, not real footage. Each bar is a 5-second window split into its three scores, and the 12 picked windows fill the 60-second recap. I do not post the real footage because it shows classmates.

## Workflow

```mermaid
flowchart TD
    A["Day of video<br/>files named YYYYMMDD_HHMMSS.mp4"] --> B["Cut into 5-second windows"]
    B --> C["Sample 3 frames per window<br/>shrunk to 640 px"]
    C --> D["Quality<br/>sharpness: variance of the Laplacian"]
    C --> E["CLIP score<br/>ViT-B/32 vs good-moment and boring prompts"]
    C --> F["Novelty<br/>1 - similarity to the day's average embedding"]
    D --> G["Within-day percentile rank<br/>per signal"]
    E --> G
    F --> G
    G --> H["Weighted blend<br/>clip 0.5, quality 0.3, novelty 0.2"]
    H --> I["Window score from 0 to 1"]
    I --> J["MMR selection<br/>6 to 12 windows, varied in look and time"]
    J --> K["Stitch in time order<br/>60-second recap"]
```

## My contribution

I am on the ML team and built two merged pieces of the pipeline in the team repo:

- **CLIP embedding stage** (SIG-22): samples frames from each window and embeds them with CLIP ViT-B/32, with a nearest-neighbor check on the embeddings.
- **Scoring pipeline MVP** (SIG-63): the quality, CLIP and novelty signals, the percentile ranking and weighted blend, MMR selection of the recap windows, and an evaluation script.

## Result

The pipeline scores video only (no audio) and runs on CPU, at about 26 seconds of compute per minute of footage on a laptop. I evaluate it with Spearman correlation and top-10 recall against human ratings, but my test set is only 3 short videos and the ratings were drafted from contact sheets, not by the person who filmed. Those numbers are indicative only, so I am not reporting them until the team's ground-truth footage exists.

## Tools

Python, PyTorch, OpenCLIP, OpenCV, NumPy, SciPy.

## Code availability

This is a team project and its code is in the team's repository, not here. I am glad to talk through my part directly. Reach out at vdkarthikeya@berkeley.edu.
