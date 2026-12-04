# Hand Rehabilitation Tracker Architecture and Technology

## Purpose and implementation status

This document explains the hand-tracking architecture shown in the supplied diagram and sets out the research contribution for the Hand Rehabilitation Tracker. The diagram describes a two-model vision pipeline: a palm detector finds a hand region, and a landmark model estimates its joints. The project will use landmark tracking as an input layer, then develop and evaluate a custom temporal model for rehabilitation movements. The runnable prototype now runs its own implementation of this two-model pipeline (`backends/blaze.py`) on TFLite CPU, Coral Edge TPU and Hailo-8 engines, with MediaPipe Tasks kept as a reference. The custom temporal movement model is not implemented yet. The measurement protocol for the five hardware configurations is in [benchmarking.md](benchmarking.md).

The distinction matters when presenting the work. The pretrained hand tracker supplies joint coordinates, but it does not decide whether a rehabilitation repetition was performed correctly. The proposed contribution is the exercise-specific model, its labeled data, participant-level evaluation, and a patient-facing workflow. The existing threshold counter remains the baseline until the custom model has been trained and compared with it.

## System overview

The application converts camera frames into hand landmarks, derives movement signals from landmark geometry, detects exercise cycles, and displays or stores summary metrics. It does not train a model during a session. It stores session metrics rather than raw video.

```mermaid
flowchart LR
    A[Webcam, Pi camera, or video] --> B[Frame capture and color conversion]
    B --> C[Hand detector and landmark estimator]
    C --> D[21 landmarks, confidence, handedness]
    D --> E[Hand selection and quality checks]
    E --> F[Current baseline\nnormalized geometry and hysteresis]
    E --> G[Planned custom model\ntemporal movement classifier]
    F --> H[Repetitions and movement metrics]
    G --> H
    H --> I[Patient practice interface]
    H --> J[Local session metrics]
```

The proposed accelerator pipeline expands the vision stage into two explicit models:

```mermaid
flowchart LR
    A[RGB camera frame] --> B[BlazePalm Lite detector\n192 x 192]
    B --> C[Anchor decode and NMS]
    C --> D[Oriented palm box and keypoints]
    D --> E[Rotate and crop hand ROI\n224 x 224]
    E --> F[Hand landmark model]
    F --> G[21 x,y,z landmarks]
    F --> H[Presence score]
    F --> I[Handedness]
    G --> J[Undo crop and rotation]
    H --> K[HandFrame]
    I --> K
    J --> K
    K --> L[Custom temporal model\nplanned research component]
    L --> M[Repetition state and quality metrics]
```

The model stage shown after landmark estimation is the project's proposed research component. The current program uses the existing threshold-based exercise logic instead.

The architecture image labels the layer counts and the detector's anchor count as approximate. Treat those values as design references rather than verified measurements of the `.task` file included in this project.

## Two-stage hand-vision pipeline

### Palm detection

The first model scans a resized, normalized RGB frame at 192 by 192 pixels. It predicts whether anchor regions contain a palm and estimates a bounding box with palm keypoints. Anchors are predefined reference boxes tiled across the image at different positions and scales. The detector evaluates them in one pass, which is the single-shot detection approach shown in the diagram.

The score head gives a palm probability for each anchor. The box head predicts the box offsets and palm keypoints relative to that anchor. Anchor decoding converts those relative predictions into image coordinates. Non-maximum suppression, or NMS, removes overlapping detections that describe the same palm. The surviving box and keypoints describe an oriented hand region.

BlazePalm uses a lightweight convolutional feature extractor. The diagram shows a convolution stem, BlazeBlock-style encoder, and feature-pyramid-style upsampling and merging. The encoder captures features at more than one image scale; the merged feature maps help the detector find both large nearby hands and smaller distant hands. These details follow the supplied architecture diagram and the published MediaPipe Hands design.

### Hand landmark estimation

The second model receives a hand crop that has been rotated and scaled so the palm is in a consistent orientation and occupies most of a 224 by 224 input. This focuses the model on finger and joint geometry instead of asking it to search the full camera image again.

The landmark model uses convolutional features, including residual depthwise-separable blocks in the diagram. A depthwise-separable convolution applies spatial filtering per channel and then mixes channels with a pointwise convolution. It can reduce computation compared with a standard convolution. Residual connections add a block's input to its output, helping information move through a deeper network. The shared feature vector feeds three output heads:

| Output head | Meaning | How the application uses it |
|---|---|---|
| Landmarks | 21 points, each with x, y, and relative z coordinates | Supplies wrist, thumb, and fingertip geometry for exercise calculations |
| Presence | Probability that the crop contains a hand | Helps reject missing or uncertain detections |
| Handedness | Left or right classification and score | Lets the user select which hand to count |

The model estimates landmarks in the transformed crop. The post-processing stage reverses the crop, scale, and rotation so coordinates align with the original camera frame. The published MediaPipe pipeline describes this palm-detector-plus-landmark-model structure and 21-point hand skeleton [1].

## Current runnable implementation

The current laptop path is `MediaPipeCPU` in `src/handrehab/backends/mediapipe_cpu.py`. It opens `models/hand_landmarker.task` using MediaPipe Tasks, converts OpenCV BGR frames to RGB, and calls the `HandLandmarker` in video mode with increasing timestamps. It requests up to two hands, then returns the selected side as a `HandFrame` containing 21 normalized x/y/z coordinates, a confidence score, and a handedness label.

MediaPipe Tasks packages the hand-tracking models behind a task asset and API. The Python code therefore loads one `.task` file. It does not instantiate the palm detector and landmark model as two separate TFLite interpreters. The repository README supplies a download command for the float16 Hand Landmarker task asset.

The handedness label is read directly from the Tasks result. For an unmirrored input, the label refers to the subject's hand; horizontally mirroring the image reverses the label. This is why the application should not swap the labels for an ordinary unmirrored webcam frame [2].

## Movement features and counting

The exercise layer consumes landmarks rather than video. It measures distances in the image plane and divides them by palm length, defined as the distance from wrist landmark 0 to middle-finger MCP landmark 9. This normalization reduces the effect of hand size and camera distance. The current exercise signals use x and y coordinates; they do not yet use the model's z coordinate.

For finger tapping, the tracker measures the distance between thumb tip 4 and index tip 8, divided by palm length. The default cycle requires the fingers to move apart above 0.60 and then return below 0.25. Open/close uses mean fingertip-to-wrist distance divided by palm length, with default thresholds of 1.6 for open and 1.0 for closed. Finger sequence mode watches the thumb approach the index, middle, ring, and little fingertips in order.

The cycle exercises use hysteresis. A counter first needs to cross the high threshold, then cross the low threshold before it records a cycle. Requiring both transitions prevents a small amount of landmark jitter near one threshold from creating repeated counts. The metrics layer derives count, rate, mean cycle amplitude, amplitude decay, slowing, and pauses from completed cycles.

## Custom rehabilitation movement model

To make the work more than an integration of a pretrained hand tracker, the next model should recognize movement over time. A proposed temporal convolutional network would receive a short sliding window of normalized 21-point landmark vectors. Each point contains x, y, and relative z coordinates, with positions expressed relative to the wrist and scaled by palm length. The model would classify exercise phases such as fingers apart, fingers touching, hand open, hand closed, and no valid hand. A small state machine would turn phase transitions into repetition counts and reject incomplete or low-confidence cycles.

This design keeps the general hand detector separate from the rehabilitation task. MediaPipe provides a reproducible landmark baseline now; a later detector backend could supply the same `HandFrame` interface. The custom temporal model can then be compared against the existing normalized-distance thresholds using the same input frames. The classifier is a proposal, not an implemented or trained model. We must collect and label data before claiming it improves recognition.

The research comparison should include at least the following models:

| Model | Input | Role in evaluation |
|---|---|---|
| Threshold baseline | Palm-normalized distances from landmarks | Current implementation and reference result |
| Custom temporal model | Labeled windows of landmark sequences | Proposed exercise-specific classifier |
| Optional deployment model | Quantized TFLite version of the selected custom model | Measures edge-device speed and any accuracy change after quantization |

Evaluation should split data by participant, not by randomly selected frames. Frames from the same person or recording session are highly correlated; putting near-identical frames in both training and test data would inflate reported performance. Report repetition-count error, missed-repetition rate, false counts per minute, phase precision and recall, detection availability, and inference latency. Compare every result with the threshold baseline.

## Frame quality, interface, and data flow

The camera layer accepts an OpenCV webcam index or video path, a Raspberry Pi camera source through Picamera2, or a synthetic source for logic checks. The runner measures inference latency and throughput. It also reports frame-quality categories so a low count can be separated into no detection, wrong-hand selection, low confidence, and accepted frames.

The patient-facing desktop interface uses plain exercise names, large controls, a live hand preview, large repetition totals, and direct feedback such as “I can't see your hand yet.” Users can pause or finish whenever they need. The interface avoids requiring patients to understand confidence scores, normalized distances, or model names. Recent practice history shows repetitions and duration. A session is appended to a CSV file when it ends. The default logging policy records metrics only; it does not save camera frames.

These usability choices follow accessibility guidance for readable contrast, clear labels, and sufficiently large controls [5]. They are a starting point for testing with intended users, not evidence that the interface is accessible to every person with a motor or visual impairment. Patient and clinician feedback should shape the next revisions.

## Hardware backends and deployment path

| Backend | Intended target | Current status |
|---|---|---|
| MediaPipe Tasks CPU | Laptop development; reference for parity checks | Implemented |
| TensorFlow Lite CPU (`tflite`) | Raspberry Pi 4 or 5, CPU/XNNPACK, 4 threads | Implemented in `backends/blaze.py` + `engines.py`: anchors, weighted NMS, rotated ROI, landmark un-projection, tracking shortcut. Matches MediaPipe Tasks to 1.1 % of palm length on sample images |
| Coral Edge TPU (`coral`) | Raspberry Pi 4/5 with Coral USB, full-INT8 `edgetpu_compiler` models | Engine implemented (Edge TPU delegate, INT8 quantise/de-quantise); models built by `scripts/build_coral_models.sh`; awaiting hardware measurement |
| Hailo-8 (`hailo`) | Raspberry Pi 5 with AI HAT+, Model Zoo HEFs | Engine implemented (HailoRT InferModel API, shared VDevice scheduler, per-scale output handling); awaiting hardware measurement |
| Synthetic | Tests and logic demonstrations without a camera | Implemented; generated landmarks are not real-world training data |

The supplied diagram is useful for the future TFLite-style deployment because it makes the palm detector, crop transform, landmark model, and output decoding explicit. The current CPU path uses MediaPipe's packaged Task and should be treated as a reference implementation for behavior, not as proof that the accelerator backends are complete.

## Dataset and validation

This repository does not contain a labeled participant dataset, and the project does not train the MediaPipe model. The synthetic hand generator produces artificial landmark sequences for logic tests. It can check whether the exercise counter responds to controlled motion, but it cannot measure camera detection accuracy or rehabilitation movement performance on real hands.

### Recommended public dataset: HUBU-FIS Finger Tapping

Use the [HUBU-FIS Finger Tapping dataset](https://doi.org/10.5281/zenodo.17738775) as the first public benchmark for the finger-tapping part of the project. It contains 234 videos of people with Parkinson's disease and controls performing standardized finger tapping, covering left and right hands. The accompanying `fis_diagnostic.csv` maps each clip to an UPDRS rating. The dataset archive is approximately 10.8 GB. The University of Burgos record lists the dataset as CC BY 4.0; cite the dataset authors and follow the attribution terms when using or redistributing material [6].

This is the closest match to the camera-based use case, but its labels do not mark every tap, finger joint, or movement phase. Therefore it can support a public-data benchmark and movement-severity analysis, but it is not a ready-made, frame-labeled training set for accurate repetition counting. For counting, extract landmarks from the videos, then manually annotate tap boundaries and quality labels in a participant-balanced subset. Keep the original videos out of this repository; document where the data was obtained and keep the dataset's attribution with any derived research artifacts.

The practical model contribution should be a compact temporal model trained by this project on normalized landmark sequences, with MediaPipe acting only as the initial landmark extractor. Compare the temporal model against the current threshold counter, using participant-level train, validation, and test splits. This makes the exercise-recognition model project-specific without claiming that the project has recreated or trained a general-purpose hand detector. Training a new detector or landmark network would require a separate, much larger set with annotated hand joints; HUBU-FIS does not provide those annotations.

Before finalizing experiments, confirm that the HUBU-FIS recording conditions match the intended webcam setup. If the camera angle, crop, or lighting differs, collect an additional consented sample under the app's expected conditions and report it as a separate evaluation set. Patient data and the public dataset must be handled under the applicable research and privacy rules.

The original MediaPipe Hands research describes training its landmark model using annotated real images together with rendered synthetic hands. That is background on the published approach, not a dataset bundled with this repository or a verified data-provenance statement for the exact downloaded task asset [1]. HUBU-FIS is the recommended public movement dataset; the custom rehabilitation model should use landmark sequences labeled by exercise phase and repetition boundary, adding annotations where the public dataset does not provide them. Record varied camera positions, lighting, hand sizes, and movement speeds. If the study needs to evaluate hand-detection failure or train a new landmark model, collect a separate, consented image set with annotated joints. Any work with patients requires the appropriate institutional review, informed consent, and data-handling plan before collection.

The training data should include participants with a range of movement abilities, rather than only able-bodied volunteers, if the intended use includes people with motor impairments. The model's accuracy must be reported separately across relevant groups when the sample size supports that analysis. The participant-level test split must remain untouched until final evaluation.

The current prototype is not a medical device and has not been clinically validated. Its exercise counts and motion summaries should be treated as engineering measurements until testing against labeled ground truth establishes their accuracy. A clinician should define any exercise plan, repetitions, and stopping guidance; the application should not prescribe treatment.

## Laptop measurement and what it indicates

The reported laptop run processed 594 frames over about 29.2 seconds, with 12.3 FPS, 40.3 ms mean inference latency, and 2 completed finger taps. It also reported 464 dropout frames. This run occurred before correcting the application's handedness mapping. The old aggregate dropout number does not identify how many frames failed because of a wrong hand label, missing landmarks, or low confidence. The dashboard's quality breakdown is intended to make that distinction visible on a new run.

## Glossary

| Term | Explanation |
|---|---|
| Anchor | A predefined box used as a reference for predicting a palm location and size |
| BlazeBlock | A lightweight convolutional block used in the palm detector design |
| Feature pyramid | A set of feature maps at different scales, merged to improve detection across object sizes |
| Hand ROI | The rotated and cropped image region that contains one hand |
| Landmark | A named point on the hand skeleton, such as the wrist or a fingertip |
| NMS | Non-maximum suppression; removes duplicate overlapping detections |
| Presence score | The model's confidence that a hand is present in the selected crop |
| Hysteresis | A two-threshold rule that requires an outward and return transition before counting a cycle |

## References

1. Fan Zhang et al., [MediaPipe Hands On-device Real-time Hand Tracking](https://arxiv.org/abs/2006.10214), 2020. The paper describes the palm detector and landmark model pipeline and the training approach for the published system.
2. Google AI Edge, [MediaPipe Tasks Vision Python API](https://ai.google.dev/edge/api/mediapipe/python/mp/tasks/vision). The Hand Landmarker API returns landmark results and handedness classifications; mirroring the input image changes the left/right interpretation.
3. Google Research, [On-device Real-time Hand Tracking with MediaPipe](https://research.google/blog/on-device-real-time-hand-tracking-with-mediapipe/), 2019. Background on BlazePalm, hand crops, and 21-point hand tracking.
4. This repository's [README](../README.md), [landmark geometry](../src/handrehab/landmarks.py), [exercise logic](../src/handrehab/exercises.py), [MediaPipe backend](../src/handrehab/backends/mediapipe_cpu.py), and [session logger](../src/handrehab/session.py).
5. W3C Web Accessibility Initiative, [WCAG 2.2 Quick Reference](https://www.w3.org/WAI/WCAG22/quickref/), including contrast and target-size criteria.
6. Javier Amo-Salas, Álvaro García-Bustillo, and Esther Cubo, [HUBU-FIS Finger Tapping dataset](https://doi.org/10.5281/zenodo.17738775), Zenodo, 2025. Dataset description, video/CSV contents, and version information; the [University of Burgos record](https://investigacion.ubu.es/documentos/6929cd0fc4023766706c6131?lang=en_US) lists the CC BY 4.0 license.
