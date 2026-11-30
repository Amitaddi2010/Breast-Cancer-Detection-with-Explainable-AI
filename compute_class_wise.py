import os, cv2, torch, numpy as np, json
from seg_dataset_v2 import get_seg_v2_dataloaders
from run_master_benchmark_and_eval import compute_image_metrics, tta_predict
from unet import get_unet
from unet_plus_plus import get_unetpp
from repsegnet import get_repsegnet
from repsegnet_v2 import get_repsegnet_v2
from postprocess import postprocess_mask
from config import DEVICE, SEG_ENCODER_NAME, UNET_CHECKPOINT, UNETPP_CHECKPOINT, REPSEGNET_CHECKPOINT, REPSEGNET_V2_CHECKPOINT

print("Loading dataset...", flush=True)
_, _, test_loader = get_seg_v2_dataloaders(img_size=512, use_copy_paste=False, batch_size=1)
print(f"Test samples: {len(test_loader.dataset)}", flush=True)

models = {
    'Classic U-Net': (get_unet().to(DEVICE), UNET_CHECKPOINT, False),
    'UNet++': (get_unetpp(deep_supervision=True).to(DEVICE), UNETPP_CHECKPOINT, False),
    'RepSegNet V1': (get_repsegnet().to(DEVICE), REPSEGNET_CHECKPOINT, False),
    'RepSegNet V2 (Proposed)': (get_repsegnet_v2(encoder_name=SEG_ENCODER_NAME, deep_supervision=True).to(DEVICE), REPSEGNET_V2_CHECKPOINT, True),
}

results = {}
for name, (m, ckpt, is_v2) in models.items():
    print(f"Evaluating {name}...", flush=True)
    m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    m.eval()
    benign_m = []
    malig_m = []
    
    for idx, (imgs, masks) in enumerate(test_loader):
        path = test_loader.dataset.samples[idx]
        is_benign = 'benign' in os.path.basename(path).lower()
        with torch.no_grad():
            imgs = imgs.to(DEVICE)
            preds = tta_predict(m, imgs)
            preds_bin = (preds > 0.5).float()
            p_np = preds_bin[0, 0].cpu().numpy()
            if is_v2:
                p_np = postprocess_mask(p_np, min_size=150)
            t_np = masks[0, 0].numpy()
            if t_np.shape != (512, 512):
                t_np = cv2.resize(t_np, (512, 512), interpolation=cv2.INTER_NEAREST)
            if t_np.sum() > 0:
                met = compute_image_metrics(p_np, t_np)
                if is_benign:
                    benign_m.append(met)
                else:
                    malig_m.append(met)
    
    results[name] = {
        'benign': {k: round(float(np.mean([x[k] for x in benign_m])), 2) for k in ['accuracy', 'precision', 'sensitivity', 'specificity', 'dice', 'iou', 'hd95', 'assd']},
        'malignant': {k: round(float(np.mean([x[k] for x in malig_m])), 2) for k in ['accuracy', 'precision', 'sensitivity', 'specificity', 'dice', 'iou', 'hd95', 'assd']},
        'overall': {k: round(float(np.mean([x[k] for x in benign_m + malig_m])), 2) for k in ['accuracy', 'precision', 'sensitivity', 'specificity', 'dice', 'iou', 'hd95', 'assd']}
    }
    print(f"Done {name}: Overall Dice = {results[name]['overall']['dice']}%, Benign = {results[name]['benign']['dice']}%, Malignant = {results[name]['malignant']['dice']}%", flush=True)

out_file = 'outputs/class_wise_segmentation_results.json'
with open(out_file, 'w') as f:
    json.dump(results, f, indent=2)
print(f"Successfully saved to {out_file}", flush=True)
