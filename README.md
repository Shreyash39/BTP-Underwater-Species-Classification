# Explainable Deep Learning for Underwater Species Classification

Chaudhari Shreyash Kiran, 2303308 · IIT Goa  
Supervisor: Dr. Clint P. George · Mentor: Brijesh Vishwakarma

[Final report](Final/BTP_Final_Report_2303308.pdf) · [Final presentation and speaker notes](Final/BTP_2303308_Submission_Talk.pptx) · [Overleaf source with figures](Final/BTP_Final_Report_2303308_Overleaf.zip)

## Where to find the evidence

| Stage | Inputs and implementation | Saved evidence |
|---|---|---|
| Four-photo baseline | Four JPEGs, ResNet50 script and Colab notebook in [PreMidsem](PreMidsem) | The executed notebook prints all 28 image–method rows. Its confidence-change column is a logit difference. |
| AQUA20 | [Experiment 2](PostMidsem%20BTP), including both source splits, dataset card, script and executed notebook | AQUA20_CAM_Final_Backup.zip contains the checkpoint, validation indices, per-image and aggregate tables, classification report and plots. The duplicate register records exact matches. |
| WildFish163, 40 photos | [Dataset and experiments](BTP_WildFish), ImageNet ResNet18 and nine methods plus two controls | [Initial results](BTP_WildFish/results/resnet18_imagenet_train). Exclude the historical Eigen-CAM ROAD value because tied heat values invalidated the intended removal count. The five-photo prototype is in results/road_drop. |
| WildFish163, eight additional photos | [Annotation tool and metric code](BTP_WildFish/metric_pilot), pilot_images and saved model inputs | [Corrected results](BTP_WildFish/results/final_metric_pilot_corrected) contain predictions, outlines, boxes, heatmaps, scored grids and four metric directories. [Final table](BTP_WildFish/results/final_metric_pilot_corrected/summary.csv). The unsuffixed run is historical. |

## Reproducing the experiments

Clone with Git LFS installed and run `git lfs pull` inside the clone to materialise dataset objects. The saved CSVs, figures and notes can be inspected without training.

**Baseline.** In a scratch directory copy the two Python scripts from PreMidsem, create sample_images and copy its four JPEGs there. Run `python cam_comparison.py` followed by `python make_comparison_grid.py`. The standalone script includes the float32 conversion applied in the original Colab. The executed notebook preserves the historical output. PyTorch/torchvision may download ImageNet weights on first use.

**AQUA20.** Use the dependencies in the script header, plus torch and torchvision. From a fresh working directory, extract aqua20_resnet50.pt from the final backup. Run the supplied script by its path with `cams --per_class 2` and `hero --cls Fish`. For a fresh fit use `train --epochs 8` in a separate directory. The script reads the adjacent AQUA20 folder when present, otherwise fetches the [recorded dataset revision](https://huggingface.co/datasets/taufiktrf/AQUA20/tree/5ccc9d6b8d872f6f7be16803ee0020f2107aa732). The ZIP retains the as-run script. A fresh training run may differ by software or hardware.

**WildFish163.** See [pilot run guide](BTP_WildFish/metric_pilot/RUN_GUIDE.txt) for commands and the saved [runtime settings](BTP_WildFish/results/final_metric_pilot_corrected/cam_setup.json). Use a separate output directory for a fresh run. With the project dependencies installed, run `python metric_pilot/test_metric_regressions.py` from BTP_WildFish for the correction checks. The pretrained torchvision ResNet18 uses its standard IMAGENET1K_V1 weights. The classifier keeps its ImageNet labels.

The separate [spatial-control table](Final/spatial_controls.csv) reproduces the centre-Gaussian and uniform AP controls in the report. Run `python metric_pilot/check_spatial_controls.py` from BTP_WildFish to print it.

The supplied WildFish163 extracted validation folder includes empty files. The two original Parquet sources are included. The reported 40-photo and eight-photo runs used training-folder images. Counts of directory entries should not be interpreted as usable validation images or species accuracy.
