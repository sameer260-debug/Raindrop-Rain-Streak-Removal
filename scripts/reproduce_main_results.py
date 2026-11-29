import os, sys, time, random, subprocess, importlib.util, zipfile
from pathlib import Path
import numpy as np, pandas as pd, torch, cv2
from ultralytics import YOLO
from tqdm.auto import tqdm
import gdown
SEED=42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
print("Random seed:", SEED)
device=torch.device(os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
print("Device:",device, "Torch:",torch.__version__)
if device.type=="cuda": print(torch.cuda.get_device_name(0))
root=Path(__file__).resolve().parents[1]
work=root/".work"; work.mkdir(exist_ok=True)
out=root/"results"/"reproduced"; out.mkdir(parents=True,exist_ok=True)
repo=work/"DeRaindrop"
if not repo.exists(): subprocess.run(["git","clone","https://github.com/rui1996/DeRaindrop.git",str(repo)],check=True)
print("Baseline commit:",subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip())
source=repo/"models/generator.py"
patched=source.read_text().replace(".cuda()", ".to(input.device)")
# Original notebook uses device-aware tensor allocation.
local=work/"generator.py"; local.write_text(patched)
spec=importlib.util.spec_from_file_location("generator",local)
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
model=module.Generator().to(device)
model.load_state_dict(torch.load(repo/"weights/gen.pkl",map_location="cpu",weights_only=True),strict=True); model.eval()
data=Path(os.environ.get("TEST_A_DIR",str(work/"dataset/test_a")))
if not data.exists():
    archive=work/"dataset/test_a.zip"; archive.parent.mkdir(exist_ok=True)
    if not archive.exists(): gdown.download_folder(url="https://drive.google.com/drive/folders/1e7R76s6vwUJxILOcAsthgDLPSnOrQ49K",output=str(archive.parent),quiet=False)
    with zipfile.ZipFile(archive) as z: z.extractall(archive.parent)
valid_pairs=[(data/"data"/f"{i}_rain.png",data/"gt"/f"{i}_clean.png") for i in range(58)]
assert all(a.is_file() and b.is_file() for a,b in valid_pairs), "Set TEST_A_DIR to extracted official test_a directory"
restored_dir=work/"restored"; restored_dir.mkdir(exist_ok=True)
attention_dir=work/"attention"; attention_dir.mkdir(exist_ok=True)
metrics_dir=out
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
display=print
import torch
import cv2
import numpy as np
import time

def align_to_four(image):
    h, w = image.shape[:2]

    h = (h // 4) * 4
    w = (w // 4) * 4

    return image[:h, :w]


def restore_image(image):

    image = align_to_four(image)

    input_tensor = (
        torch.from_numpy(
            image.astype(np.float32) / 255.0
        )
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():
        masks, frame1, frame2, output = model(
            input_tensor
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    processing_time = time.perf_counter() - start_time

    restored = (
        output.squeeze(0)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )

    restored = np.clip(
        restored * 255, 0, 255
    ).astype(np.uint8)

    attention_map = (
        masks[-1].squeeze().cpu().numpy()
    )

    return restored, attention_map, processing_time


print("Restoration function created successfully!")

from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity

def calculate_metrics(image, ground_truth):

    psnr_value = peak_signal_noise_ratio(
        ground_truth,
        image,
        data_range=255
    )

    ssim_value = structural_similarity(
        ground_truth,
        image,
        channel_axis=2,
        data_range=255,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False
    )

    return psnr_value, ssim_value


print("PSNR and SSIM functions created successfully!")

import pandas as pd
from tqdm.auto import tqdm

records = []

for rainy_path, clean_path in tqdm(
    valid_pairs,
    desc="Evaluating Test A"
):

    image_id = rainy_path.stem.removesuffix("_rain")

    # Read images
    rainy = cv2.imread(str(rainy_path))
    clean = cv2.imread(str(clean_path))

    # Align dimensions
    rainy = align_to_four(rainy)
    clean = align_to_four(clean)

    # Restore rainy image
    restored, attention, inference_time = restore_image(
        rainy
    )

    assert restored.shape == clean.shape

    # Calculate baseline metrics
    psnr_before, ssim_before = calculate_metrics(
        rainy, clean
    )

    # Calculate restored metrics
    psnr_after, ssim_after = calculate_metrics(
        restored, clean
    )

    # Save restored image
    saved = cv2.imwrite(
        str(restored_dir / f"{image_id}_restored.png"),
        restored
    )

    if not saved:
        raise IOError(f"Failed to save image {image_id}")

    # Save attention map
    np.save(
        attention_dir / f"{image_id}_attention.npy",
        attention
    )

    plt.imsave(
        attention_dir / f"{image_id}_attention.png",
        attention,
        cmap="jet"
    )

    # Record experimental results
    records.append({
        "Image_ID": image_id,
        "Width": rainy.shape[1],
        "Height": rainy.shape[0],
        "PSNR_Before": psnr_before,
        "PSNR_After": psnr_after,
        "Delta_PSNR": psnr_after - psnr_before,
        "SSIM_Before": ssim_before,
        "SSIM_After": ssim_after,
        "Delta_SSIM": ssim_after - ssim_before,
        "Inference_Time_s": inference_time
    })

evaluation_df = pd.DataFrame(records)

evaluation_df.to_csv(
    metrics_dir / "test_a_evaluation.csv",
    index=False
)

print("\nBatch evaluation completed!")
print("Total images processed:", len(evaluation_df))

display(evaluation_df.head(10))


yolo_model=YOLO(str(work/"yolov8n.pt")); yolo_model.to(device)
CONF_THRESHOLD=.25; IOU_THRESHOLD=.45; IMAGE_SIZE=640; YOLO_DEVICE=0 if device.type=="cuda" else "cpu"
valid_triplets=[(i,a,restored_dir/f"{i}_restored.png",b) for i,(a,b) in enumerate(valid_pairs)]
yolo_detection_dir=work/"detections"
for condition in ["rainy","restored","clean"]: (yolo_detection_dir/condition).mkdir(parents=True,exist_ok=True)
import numpy as np
import time

def detect_objects(image_path):

    # Read image in BGR format
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read {image_path}")

    # Consistent spatial alignment
    h, w = image.shape[:2]

    image = image[
        :h // 4 * 4,
        :w // 4 * 4
    ].copy()

    # Run YOLO inference
    results = yolo_model.predict(
        source=image,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        imgsz=IMAGE_SIZE,
        device=YOLO_DEVICE,
        verbose=False
    )

    result = results[0]

    detections = []

    for box in result.boxes:

        class_id = int(box.cls.item())

        detections.append({
            "class_id": class_id,
            "class_name": yolo_model.names[class_id],
            "confidence": float(box.conf.item()),
            "bbox": box.xyxy[0].cpu().tolist()
        })

    annotated_image = result.plot()

    inference_time = result.speed["inference"] / 1000

    return {
        "image": image,
        "annotated_image": annotated_image,
        "detections": detections,
        "object_count": len(detections),
        "mean_confidence": (
            np.mean([
                d["confidence"] for d in detections
            ])
            if detections else np.nan
        ),
        "inference_time": inference_time
    }

print("YOLO detection function created successfully!")

from tqdm.auto import tqdm
import time

batch_records = []
object_records = []

batch_start = time.perf_counter()

for image_id, rainy_path, restored_path, clean_path in tqdm(
    valid_triplets,
    desc="YOLO Batch Evaluation",
    total=len(valid_triplets)
):

    image_conditions = [
        ("rainy", rainy_path),
        ("restored", restored_path),
        ("clean", clean_path)
    ]

    for condition, image_path in image_conditions:

        result = detect_objects(image_path)

        batch_records.append({
            "Image_ID": image_id,
            "Condition": condition,
            "Objects_Detected": result["object_count"],
            "Mean_Confidence": result["mean_confidence"],
            "Inference_Time_ms": result["inference_time"] * 1000
        })

        for detection in result["detections"]:

            x1, y1, x2, y2 = detection["bbox"]

            object_records.append({
                "Image_ID": image_id,
                "Condition": condition,
                "Class_ID": detection["class_id"],
                "Object_Class": detection["class_name"],
                "Confidence": detection["confidence"],
                "X1": x1,
                "Y1": y1,
                "X2": x2,
                "Y2": y2
            })

        output_path = (
            yolo_detection_dir /
            condition /
            f"{image_id}_{condition}.png"
        )

        if not cv2.imwrite(
            str(output_path),
            result["annotated_image"]
        ):
            raise IOError(f"Failed to save {output_path}")

batch_time = time.perf_counter() - batch_start

batch_df = pd.DataFrame(batch_records)

objects_df = pd.DataFrame(
    object_records,
    columns=[
        "Image_ID", "Condition", "Class_ID",
        "Object_Class", "Confidence",
        "X1", "Y1", "X2", "Y2"
    ]
)

print("\nBatch YOLO evaluation completed!")
print("Total image triplets:", len(valid_triplets))
print("Total images processed:", len(batch_df))
print("Total object detections:", len(objects_df))
print(f"Total processing time: {batch_time:.2f} seconds")

display(batch_df.head(9).round(4))

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area1 = (
        max(0, box1[2] - box1[0]) *
        max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0]) *
        max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


print("IoU function created successfully!")

print("\nFunction verification:")

print("Identical boxes:",
      calculate_iou(
          [0, 0, 100, 100],
          [0, 0, 100, 100]
      ))

print("Non-overlapping boxes:",
      calculate_iou(
          [0, 0, 100, 100],
          [200, 200, 300, 300]
      ))

print("Partially overlapping boxes:",
      calculate_iou(
          [0, 0, 100, 100],
          [50, 50, 150, 150]
      ))

bbox_columns=["X1","Y1","X2","Y2"]
from scipy.optimize import linear_sum_assignment

def match_detections(
    predictions,
    references,
    iou_threshold=0.50
):

    predictions = predictions.reset_index(drop=True)
    references = references.reset_index(drop=True)

    n_pred = len(predictions)
    n_ref = len(references)

    iou_matrix = np.zeros((n_pred, n_ref))

    for i, pred in predictions.iterrows():

        for j, ref in references.iterrows():

            if pred["Class_ID"] != ref["Class_ID"]:
                continue

            pred_box = pred[bbox_columns].to_numpy()
            ref_box = ref[bbox_columns].to_numpy()

            iou_matrix[i, j] = calculate_iou(
                pred_box, ref_box
            )

    matches = []

    if n_pred > 0 and n_ref > 0:

        valid = iou_matrix >= iou_threshold

        # Prioritize the number of valid matches,
        # then maximize their total IoU.

        bonus = min(n_pred, n_ref) + 1

        scores = np.where(
            valid,
            bonus + iou_matrix,
            0
        )

        rows, cols = linear_sum_assignment(-scores)

        for i, j in zip(rows, cols):

            if valid[i, j]:

                matches.append({
                    "Prediction_Index": i,
                    "Reference_Index": j,
                    "Class_ID": predictions.iloc[i]["Class_ID"],
                    "IoU": iou_matrix[i, j],
                    "Prediction_Confidence":
                        predictions.iloc[i]["Confidence"],
                    "Reference_Confidence":
                        references.iloc[j]["Confidence"]
                })

    tp = len(matches)
    fp = n_pred - tp
    fn = n_ref - tp

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Matches": matches,
        "Mean_IoU": np.mean(
            [m["IoU"] for m in matches]
        ) if matches else np.nan
    }


print("One-to-one detection matching function created!")
print("IoU threshold: 0.50")
print("Class-aware matching: Enabled")
print("Matching algorithm: Hungarian assignment")

import pandas as pd
import numpy as np
from tqdm.auto import tqdm

# Identify the existing object-level dataframe
required_columns = {
    "Image_ID", "Condition", "Class_ID",
    "Confidence", "X1", "Y1", "X2", "Y2"
}

detection_df = objects_df
matching_records = []
matched_box_records = []

for image_id in tqdm(
    range(58),
    desc="Evaluating detection agreement"
):

    image_detections = detection_df[
        detection_df["Image_ID"] == image_id
    ]

    clean = image_detections[
        image_detections["Condition"] == "clean"
    ]

    for condition in ["rainy", "restored"]:

        predictions = image_detections[
            image_detections["Condition"] == condition
        ]

        result = match_detections(
            predictions,
            clean,
            iou_threshold=0.50
        )

        matching_records.append({
            "Image_ID": image_id,
            "Condition": condition,
            "Predicted_Objects": len(predictions),
            "Reference_Objects": len(clean),
            "Proxy_TP": result["TP"],
            "Proxy_FP": result["FP"],
            "Proxy_FN": result["FN"],
            "Mean_IoU": result["Mean_IoU"]
        })

        for match in result["Matches"]:

            matched_box_records.append({
                "Image_ID": image_id,
                "Condition": condition,
                **match
            })

matching_df = pd.DataFrame(matching_records)

matched_boxes_df = pd.DataFrame(
    matched_box_records
)

print("\nFull dataset matching completed!")
print("Total images evaluated: 58")
print("Matching records:", len(matching_df))
print("Matched bounding boxes:", len(matched_boxes_df))

display(matching_df.head(10))

proxy_summary_records = []

for condition in ["rainy", "restored"]:

    subset = matching_df[
        matching_df["Condition"] == condition
    ]

    tp = subset["Proxy_TP"].sum()
    fp = subset["Proxy_FP"].sum()
    fn = subset["Proxy_FN"].sum()

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0
    )

    f1 = (
        2 * precision * recall /
        (precision + recall)
        if precision + recall > 0 else 0
    )

    matched_subset = matched_boxes_df[
        matched_boxes_df["Condition"] == condition
    ]

    proxy_summary_records.append({
        "Condition": condition.capitalize(),
        "Proxy_TP": tp,
        "Proxy_FP": fp,
        "Proxy_FN": fn,
        "Proxy_Precision": precision,
        "Proxy_Recall": recall,
        "Proxy_F1": f1,
        "Mean_IoU": matched_subset["IoU"].mean()
    })

proxy_summary_df = pd.DataFrame(
    proxy_summary_records
)

display(proxy_summary_df.round(4))

rainy_matching = matching_df[
    matching_df["Condition"] == "rainy"
].set_index("Image_ID")

restored_matching = matching_df[
    matching_df["Condition"] == "restored"
].set_index("Image_ID")

error_analysis_df = pd.DataFrame({
    "Rainy_TP": rainy_matching["Proxy_TP"],
    "Restored_TP": restored_matching["Proxy_TP"],

    "Rainy_FP": rainy_matching["Proxy_FP"],
    "Restored_FP": restored_matching["Proxy_FP"],

    "Rainy_FN": rainy_matching["Proxy_FN"],
    "Restored_FN": restored_matching["Proxy_FN"]
})

error_analysis_df["Rainy_Errors"] = (
    error_analysis_df["Rainy_FP"] +
    error_analysis_df["Rainy_FN"]
)

error_analysis_df["Restored_Errors"] = (
    error_analysis_df["Restored_FP"] +
    error_analysis_df["Restored_FN"]
)

error_analysis_df["Error_Reduction"] = (
    error_analysis_df["Rainy_Errors"] -
    error_analysis_df["Restored_Errors"]
)

improved = error_analysis_df[
    error_analysis_df["Error_Reduction"] > 0
]

unchanged = error_analysis_df[
    error_analysis_df["Error_Reduction"] == 0
]

degraded = error_analysis_df[
    error_analysis_df["Error_Reduction"] < 0
]

print("Total images:", len(error_analysis_df))

print("\nDetection error analysis:")
print("Improved:", len(improved))
print("Unchanged:", len(unchanged))
print("Degraded:", len(degraded))

print("\nImages with reduced detection errors:")
display(improved)

print("\nImages with increased detection errors:")
display(degraded)

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest

before = error_analysis_df["Rainy_Errors"].to_numpy()
after = error_analysis_df["Restored_Errors"].to_numpy()

differences = before - after

n_improved = int(np.sum(differences > 0))
n_degraded = int(np.sum(differences < 0))
n_unchanged = int(np.sum(differences == 0))

# Paired Wilcoxon test
wilcoxon_result = wilcoxon(
    before,
    after,
    alternative="two-sided",
    zero_method="wilcox"
)

# Exact sign test
sign_result = binomtest(
    n_improved,
    n_improved + n_degraded,
    p=0.5,
    alternative="two-sided"
)

# Paired bootstrap
rng = np.random.default_rng(42)

n_bootstrap = 10000

indices = rng.integers(
    0,
    len(differences),
    size=(n_bootstrap, len(differences))
)

bootstrap_means = differences[indices].mean(axis=1)

ci_lower, ci_upper = np.percentile(
    bootstrap_means,
    [2.5, 97.5]
)

statistical_results_df = pd.DataFrame([{
    "Total_Images": len(differences),
    "Improved": n_improved,
    "Unchanged": n_unchanged,
    "Degraded": n_degraded,
    "Rainy_Total_Errors": before.sum(),
    "Restored_Total_Errors": after.sum(),
    "Mean_Error_Reduction": differences.mean(),
    "Bootstrap_CI_Lower": ci_lower,
    "Bootstrap_CI_Upper": ci_upper,
    "Wilcoxon_Statistic": wilcoxon_result.statistic,
    "Wilcoxon_P_Value": wilcoxon_result.pvalue,
    "Sign_Test_P_Value": sign_result.pvalue
}])

display(statistical_results_df.T)

print("\nStatistical interpretation:")

print(
    "Wilcoxon:",
    "Statistically significant"
    if wilcoxon_result.pvalue < 0.05
    else "Not statistically significant"
)

print(
    "Exact sign test:",
    "Statistically significant"
    if sign_result.pvalue < 0.05
    else "Not statistically significant"
)

print(
    f"Mean error reduction: "
    f"{differences.mean():.4f}"
)

print(
    f"95% bootstrap CI: "
    f"[{ci_lower:.4f}, {ci_upper:.4f}]"
)


rows=[["PSNR (dB)",evaluation_df.PSNR_Before.mean(),evaluation_df.PSNR_After.mean()],["SSIM",evaluation_df.SSIM_Before.mean(),evaluation_df.SSIM_After.mean()]]
for label,key in [("Proxy precision","Proxy_Precision"),("Proxy recall","Proxy_Recall"),("Proxy F1","Proxy_F1"),("Mean matched IoU","Mean_IoU")]: rows.append([label,*proxy_summary_df[key].tolist()])
main=pd.DataFrame(rows,columns=["Metric","Rainy","Restored"])
main.to_csv(out/"main_results.csv",index=False,float_format="%.4f")
for name,df in [("detections",objects_df),("proxy_summary",proxy_summary_df),("statistical_results",statistical_results_df),("per_image_matching",matching_df)]: df.to_csv(out/f"{name}.csv",index=False)
print(main.to_string(index=False)); print("Results:",out)
