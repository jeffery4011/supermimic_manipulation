# svm_camera: experiment scripts for the vision branch

Scripts used to train and evaluate the image-only banana / box_in_bin policies (run from `supermimic_manipulation/`,
paths in the scripts assume the original layout with `../runs`). `FINDINGS.md` has the measurements.
Key entry points: `train_banana_student_warm.sh` (warm-started student), `distill_multitask.py` (one student for
several tasks, DAgger), `eval_visual.sh`, `start_pose_eval.py` (start-joint perturbation), `camera_ablation.py`,
`rollout_video.py`. No data, checkpoints or videos are included.
