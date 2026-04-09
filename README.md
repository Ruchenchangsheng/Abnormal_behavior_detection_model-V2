<<<<<<< HEAD
# Abnormal_behavior_detection_model-V2

V2 trainer for the new 5-label visual anomaly system:

- `gaze_deviation`
- `frequent_mouth_movement`
- `unauthorized_person_presence`
- `leave_seat`
- `face_not_visible`

## Pipeline

1. Extract features with `feature_extract.py`
2. Mine V2 labels with `auto_label_v2.py`
3. Train with `train.py`
4. Evaluate with `eval.py`
5. Export ONNX with `export_onnx.py`

## Data outputs

- `outputs/features_v2/*.npz`
- `outputs/labels_npz/all_labels_v2.npz`
- `outputs/runs/hseq_v2/best.ckpt`
- `outputs/runs/hseq_v2/best_state.pth`
- `outputs/export/best_v2.onnx`

## Important behavior

- Feature files save both `raw_feats` and `norm_feats`.
- Auto-labeling uses `raw_feats` thresholds only.
- `frequent_mouth_movement` is generated as a weak candidate, not blindly
  promoted to a strong positive label.
- Validation metrics are computed on full-video timelines, not only on flattened
  training windows.
=======
# Abnormal_behavior_detection_model-V2
>>>>>>> 75a861d1cc3e2ade62e9ce97f2f83e083769c0d1
