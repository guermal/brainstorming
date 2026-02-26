# Utils functions for the object detection model
# IOU calculation, NMS, anchor generation, AP calculation, mAP calculation, 
# precision, recall, f1 score, frame accuracy, per class AP calculation

import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
import torchvision.ops as ops
import torchvision.io as io
import torchvision.transforms.functional as F
import numpy as np


def calculate_iou(bbox1, bbox2):
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    
    Args:
        bbox1: [x1, y1, x2, y2] format
        bbox2: [x1, y1, x2, y2] format
    
    Returns:
        IoU value between 0 and 1
    """
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    union = area1 + area2 - intersection
    
    if union == 0:
        return 0.0
    return intersection / union


def nms(bboxes, scores, threshold):
    """
    Apply Non-Maximum Suppression (class-agnostic).
    
    Note: This suppresses across ALL classes. For per-class NMS,
    use nms_per_class() instead.
    
    Args:
        bboxes: Tensor of shape (N, 4) with bounding boxes
        scores: Tensor of shape (N,) with confidence scores
        threshold: IoU threshold for suppression
    
    Returns:
        Filtered bboxes and scores after NMS
    """
    if len(bboxes) == 0:
        return bboxes, scores
    
    # Ensure tensors are on CPU for ops.nms
    if isinstance(bboxes, np.ndarray):
        bboxes = torch.from_numpy(bboxes).float()
    if isinstance(scores, np.ndarray):
        scores = torch.from_numpy(scores).float()
    
    keep_indices = ops.nms(bboxes, scores, threshold)
    return bboxes[keep_indices], scores[keep_indices]


def nms_per_class(bboxes, scores, labels, threshold):
    """
    Apply Non-Maximum Suppression per-class using torchvision's batched_nms.
    
    A "car" box will NOT suppress a "person" box even if they overlap.
    This is the recommended NMS for object detection.
    
    Args:
        bboxes: Tensor of shape (N, 4) with bounding boxes
        scores: Tensor of shape (N,) with confidence scores
        labels: Tensor of shape (N,) with class labels for each box
        threshold: IoU threshold for suppression
    
    Returns:
        Filtered bboxes, scores, and labels after per-class NMS
    """
    if len(bboxes) == 0:
        return bboxes, scores, labels
    
    # Convert to tensors if needed
    if isinstance(bboxes, np.ndarray):
        bboxes = torch.from_numpy(bboxes).float()
    if isinstance(scores, np.ndarray):
        scores = torch.from_numpy(scores).float()
    if isinstance(labels, np.ndarray):
        labels = torch.from_numpy(labels).long()
    
    # batched_nms handles per-class NMS internally
    keep_indices = ops.batched_nms(bboxes, scores, labels, threshold)
    
    return bboxes[keep_indices], scores[keep_indices], labels[keep_indices]


def match_predictions_to_gt(bboxes_pred, bboxes_gt, iou_threshold=0.5):
    """
    Match predictions to ground truth boxes and count TP, FP, FN.
    
    Args:
        bboxes_pred: Predicted bounding boxes (N, 4)
        bboxes_gt: Ground truth bounding boxes (M, 4)
        iou_threshold: IoU threshold for a valid match
    
    Returns:
        Tuple of (true_positives, false_positives, false_negatives)
    """
    # Convert to numpy if needed
    if hasattr(bboxes_pred, 'detach'):
        bboxes_pred = bboxes_pred.detach().cpu().numpy()
    if hasattr(bboxes_gt, 'detach'):
        bboxes_gt = bboxes_gt.detach().cpu().numpy()
    
    if len(bboxes_gt) == 0:
        return 0, len(bboxes_pred), 0
    if len(bboxes_pred) == 0:
        return 0, 0, len(bboxes_gt)
    
    matched_gt = set()
    true_positives = 0
    
    for pred_box in bboxes_pred:
        best_iou = 0
        best_gt_idx = -1
        
        for gt_idx, gt_box in enumerate(bboxes_gt):
            if gt_idx in matched_gt:
                continue
            iou = calculate_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_iou >= iou_threshold:
            true_positives += 1
            matched_gt.add(best_gt_idx)
    
    false_positives = len(bboxes_pred) - true_positives
    false_negatives = len(bboxes_gt) - len(matched_gt)
    
    return true_positives, false_positives, false_negatives


def calculate_precision_recall(bboxes_pred, bboxes_gt, iou_threshold=0.5):
    """
    Calculate precision and recall for object detection.
    
    Note: This is a standalone utility. For per-class metrics,
    filter boxes by class BEFORE calling this function.
    
    Args:
        bboxes_pred: Predicted bounding boxes
        bboxes_gt: Ground truth bounding boxes
        iou_threshold: IoU threshold for matching
    
    Returns:
        Tuple of (precision, recall)
    """
    tp, fp, fn = match_predictions_to_gt(bboxes_pred, bboxes_gt, iou_threshold)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    return precision, recall


def calculate_f1_score(precision, recall):
    """Calculate F1 score from precision and recall."""
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def calculate_ap(pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5):
    """
    Calculate Average Precision for ONE class using 11-point interpolation.
    
    Precision/recall are computed internally as we iterate through
    predictions sorted by confidence score.
    
    Args:
        pred_boxes: Predicted bounding boxes for this class (N, 4)
        pred_scores: Confidence scores for predictions (N,)
        gt_boxes: Ground truth bounding boxes for this class (M, 4)
        iou_threshold: IoU threshold for matching
    
    Returns:
        AP value between 0 and 1
    """
    # Convert to numpy if needed
    if hasattr(pred_boxes, 'detach'):
        pred_boxes = pred_boxes.detach().cpu().numpy()
    if hasattr(pred_scores, 'detach'):
        pred_scores = pred_scores.detach().cpu().numpy()
    if hasattr(gt_boxes, 'detach'):
        gt_boxes = gt_boxes.detach().cpu().numpy()
    
    # Handle edge cases
    if len(gt_boxes) == 0:
        return 0.0 if len(pred_boxes) > 0 else 1.0
    if len(pred_boxes) == 0:
        return 0.0
    
    # Step 1: Sort predictions by confidence (highest first)
    sorted_indices = np.argsort(-pred_scores)
    pred_boxes = pred_boxes[sorted_indices]
    
    # Step 2: Track matches and build P-R curve
    matched_gt = set()
    tp_cumulative = 0
    fp_cumulative = 0
    
    precisions = []
    recalls = []
    
    for pred_box in pred_boxes:
        # Find best matching GT box
        best_iou = 0
        best_gt_idx = -1
        
        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gt:
                continue
            iou = calculate_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        # Is this prediction a TP or FP?
        if best_iou >= iou_threshold:
            tp_cumulative += 1
            matched_gt.add(best_gt_idx)
        else:
            fp_cumulative += 1
        
        # Calculate precision and recall at this point
        precision = tp_cumulative / (tp_cumulative + fp_cumulative)
        recall = tp_cumulative / len(gt_boxes)
        
        precisions.append(precision)
        recalls.append(recall)
    
    # Step 3: Compute AP using 11-point interpolation
    ap = 0.0
    for t in np.linspace(0, 1, 11):  # 11 recall thresholds: 0, 0.1, 0.2, ..., 1.0
        # Find max precision at recall >= t
        p_at_r = [p for p, r in zip(precisions, recalls) if r >= t]
        ap += max(p_at_r) if p_at_r else 0
    
    return ap / 11


def calculate_map(gt_boxes, gt_labels, pred_boxes, pred_scores, pred_labels, 
                  num_classes, iou_threshold=0.5):
    """
    Calculate mean Average Precision (mAP) across all classes.
    
    For each class:
        1. Filter predictions and GT boxes by class
        2. Calculate AP for that class
    Then average all per-class APs to get mAP.
    
    Args:
        gt_boxes: All ground truth boxes (N, 4)
        gt_labels: Class labels for each GT box (N,)
        pred_boxes: All predicted boxes (M, 4)
        pred_scores: Confidence scores for predictions (M,)
        pred_labels: Predicted class labels (M,)
        num_classes: Total number of classes
        iou_threshold: IoU threshold for matching
    
    Returns:
        Tuple of (mAP, dict of per-class APs)
    """
    # Convert to numpy if needed
    if hasattr(gt_boxes, 'detach'):
        gt_boxes = gt_boxes.detach().cpu().numpy()
    if hasattr(gt_labels, 'detach'):
        gt_labels = gt_labels.detach().cpu().numpy()
    if hasattr(pred_boxes, 'detach'):
        pred_boxes = pred_boxes.detach().cpu().numpy()
    if hasattr(pred_scores, 'detach'):
        pred_scores = pred_scores.detach().cpu().numpy()
    if hasattr(pred_labels, 'detach'):
        pred_labels = pred_labels.detach().cpu().numpy()
    
    class_aps = {}
    
    for class_id in range(num_classes):
        # Filter by class - only compare same-class boxes
        gt_mask = (gt_labels == class_id)
        pred_mask = (pred_labels == class_id)
        
        gt_boxes_class = gt_boxes[gt_mask]
        pred_boxes_class = pred_boxes[pred_mask]
        pred_scores_class = pred_scores[pred_mask]
        
        # Skip classes with no ground truth
        if len(gt_boxes_class) == 0:
            continue
        
        # Calculate AP for this class
        ap = calculate_ap(
            pred_boxes=pred_boxes_class,
            pred_scores=pred_scores_class,
            gt_boxes=gt_boxes_class,
            iou_threshold=iou_threshold
        )
        class_aps[class_id] = ap
    
    # Compute mAP as mean of all per-class APs
    mAP = np.mean(list(class_aps.values())) if class_aps else 0.0
    
    return mAP, class_aps


# =============================================================================
# LOSS FUNCTIONS FOR TRAINING
# =============================================================================

def smooth_l1_loss(pred_boxes, gt_boxes, beta=1.0):
    """
    Smooth L1 loss (Huber loss) for bounding box regression.
    
    Less sensitive to outliers than L2 loss:
    - If |diff| < beta: loss = 0.5 * diff^2 / beta (quadratic)
    - If |diff| >= beta: loss = |diff| - 0.5 * beta (linear)
    
    Args:
        pred_boxes: Predicted boxes (N, 4)
        gt_boxes: Ground truth boxes (N, 4)
        beta: Threshold for switching between L1 and L2
    
    Returns:
        Mean smooth L1 loss
    """
    diff = torch.abs(pred_boxes - gt_boxes)
    loss = torch.where(
        diff < beta,
        0.5 * diff ** 2 / beta,
        diff - 0.5 * beta
    )
    return loss.mean()


def calculate_iou_tensor(pred_boxes, gt_boxes):
    """
    Calculate IoU between two sets of boxes (vectorized for tensors).
    
    Args:
        pred_boxes: (N, 4) tensor in [x1, y1, x2, y2] format
        gt_boxes: (N, 4) tensor in [x1, y1, x2, y2] format
    
    Returns:
        IoU tensor of shape (N,)
    """
    # Intersection coordinates
    inter_x1 = torch.max(pred_boxes[:, 0], gt_boxes[:, 0])
    inter_y1 = torch.max(pred_boxes[:, 1], gt_boxes[:, 1])
    inter_x2 = torch.min(pred_boxes[:, 2], gt_boxes[:, 2])
    inter_y2 = torch.min(pred_boxes[:, 3], gt_boxes[:, 3])
    
    # Intersection area
    inter_width = torch.clamp(inter_x2 - inter_x1, min=0)
    inter_height = torch.clamp(inter_y2 - inter_y1, min=0)
    inter_area = inter_width * inter_height
    
    # Areas of each box
    pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
    gt_area = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    
    # Union area
    union_area = pred_area + gt_area - inter_area
    
    # IoU
    iou = inter_area / (union_area + 1e-7)
    return iou


def iou_loss(pred_boxes, gt_boxes):
    """
    IoU Loss = 1 - IoU
    
    Args:
        pred_boxes: (N, 4) tensor
        gt_boxes: (N, 4) tensor
    
    Returns:
        Mean IoU loss
    """
    iou = calculate_iou_tensor(pred_boxes, gt_boxes)
    return (1 - iou).mean()


def giou_loss(pred_boxes, gt_boxes):
    """
    Generalized IoU Loss - better than L1/L2 for box regression.
    
    GIoU = IoU - (C - Union) / C
    where C is the smallest enclosing box containing both boxes.
    
    Handles non-overlapping boxes better than standard IoU.
    
    Args:
        pred_boxes: (N, 4) tensor in [x1, y1, x2, y2] format
        gt_boxes: (N, 4) tensor in [x1, y1, x2, y2] format
    
    Returns:
        Mean GIoU loss (1 - GIoU)
    """
    # Intersection
    inter_x1 = torch.max(pred_boxes[:, 0], gt_boxes[:, 0])
    inter_y1 = torch.max(pred_boxes[:, 1], gt_boxes[:, 1])
    inter_x2 = torch.min(pred_boxes[:, 2], gt_boxes[:, 2])
    inter_y2 = torch.min(pred_boxes[:, 3], gt_boxes[:, 3])
    
    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * \
                 torch.clamp(inter_y2 - inter_y1, min=0)
    
    # Areas
    pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]) * \
                (pred_boxes[:, 3] - pred_boxes[:, 1])
    gt_area = (gt_boxes[:, 2] - gt_boxes[:, 0]) * \
              (gt_boxes[:, 3] - gt_boxes[:, 1])
    union_area = pred_area + gt_area - inter_area
    
    # IoU
    iou = inter_area / (union_area + 1e-7)
    
    # Enclosing box (smallest box containing both)
    enclose_x1 = torch.min(pred_boxes[:, 0], gt_boxes[:, 0])
    enclose_y1 = torch.min(pred_boxes[:, 1], gt_boxes[:, 1])
    enclose_x2 = torch.max(pred_boxes[:, 2], gt_boxes[:, 2])
    enclose_y2 = torch.max(pred_boxes[:, 3], gt_boxes[:, 3])
    
    enclose_area = (enclose_x2 - enclose_x1) * (enclose_y2 - enclose_y1)
    
    # GIoU = IoU - (enclose_area - union_area) / enclose_area
    giou = iou - (enclose_area - union_area) / (enclose_area + 1e-7)
    
    return (1 - giou).mean()


def diou_loss(pred_boxes, gt_boxes):
    """
    Distance IoU Loss - adds center distance penalty to IoU.
    
    DIoU = IoU - (d^2 / c^2)
    where d = distance between box centers, c = diagonal of enclosing box.
    
    Faster convergence than GIoU for non-overlapping boxes.
    
    Args:
        pred_boxes: (N, 4) tensor in [x1, y1, x2, y2] format
        gt_boxes: (N, 4) tensor in [x1, y1, x2, y2] format
    
    Returns:
        Mean DIoU loss (1 - DIoU)
    """
    # Calculate IoU
    inter_x1 = torch.max(pred_boxes[:, 0], gt_boxes[:, 0])
    inter_y1 = torch.max(pred_boxes[:, 1], gt_boxes[:, 1])
    inter_x2 = torch.min(pred_boxes[:, 2], gt_boxes[:, 2])
    inter_y2 = torch.min(pred_boxes[:, 3], gt_boxes[:, 3])
    
    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * \
                 torch.clamp(inter_y2 - inter_y1, min=0)
    
    pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
    gt_area = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    union_area = pred_area + gt_area - inter_area
    
    iou = inter_area / (union_area + 1e-7)
    
    # Center points
    pred_cx = (pred_boxes[:, 0] + pred_boxes[:, 2]) / 2
    pred_cy = (pred_boxes[:, 1] + pred_boxes[:, 3]) / 2
    gt_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2
    gt_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2
    
    # Distance between centers (squared)
    center_dist_sq = (pred_cx - gt_cx) ** 2 + (pred_cy - gt_cy) ** 2
    
    # Enclosing box diagonal (squared)
    enclose_x1 = torch.min(pred_boxes[:, 0], gt_boxes[:, 0])
    enclose_y1 = torch.min(pred_boxes[:, 1], gt_boxes[:, 1])
    enclose_x2 = torch.max(pred_boxes[:, 2], gt_boxes[:, 2])
    enclose_y2 = torch.max(pred_boxes[:, 3], gt_boxes[:, 3])
    
    enclose_diag_sq = (enclose_x2 - enclose_x1) ** 2 + (enclose_y2 - enclose_y1) ** 2
    
    # DIoU
    diou = iou - center_dist_sq / (enclose_diag_sq + 1e-7)
    
    return (1 - diou).mean()


def ciou_loss(pred_boxes, gt_boxes):
    """
    Complete IoU Loss - adds aspect ratio consistency to DIoU.
    
    CIoU = IoU - (d^2/c^2) - α*v
    where v measures aspect ratio consistency, α is a trade-off parameter.
    
    Best for box regression - considers overlap, distance, AND shape.
    
    Args:
        pred_boxes: (N, 4) tensor in [x1, y1, x2, y2] format
        gt_boxes: (N, 4) tensor in [x1, y1, x2, y2] format
    
    Returns:
        Mean CIoU loss (1 - CIoU)
    """
    # Calculate IoU
    inter_x1 = torch.max(pred_boxes[:, 0], gt_boxes[:, 0])
    inter_y1 = torch.max(pred_boxes[:, 1], gt_boxes[:, 1])
    inter_x2 = torch.min(pred_boxes[:, 2], gt_boxes[:, 2])
    inter_y2 = torch.min(pred_boxes[:, 3], gt_boxes[:, 3])
    
    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * \
                 torch.clamp(inter_y2 - inter_y1, min=0)
    
    pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
    gt_area = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    union_area = pred_area + gt_area - inter_area
    
    iou = inter_area / (union_area + 1e-7)
    
    # Center distance
    pred_cx = (pred_boxes[:, 0] + pred_boxes[:, 2]) / 2
    pred_cy = (pred_boxes[:, 1] + pred_boxes[:, 3]) / 2
    gt_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2
    gt_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2
    
    center_dist_sq = (pred_cx - gt_cx) ** 2 + (pred_cy - gt_cy) ** 2
    
    # Enclosing box diagonal
    enclose_x1 = torch.min(pred_boxes[:, 0], gt_boxes[:, 0])
    enclose_y1 = torch.min(pred_boxes[:, 1], gt_boxes[:, 1])
    enclose_x2 = torch.max(pred_boxes[:, 2], gt_boxes[:, 2])
    enclose_y2 = torch.max(pred_boxes[:, 3], gt_boxes[:, 3])
    
    enclose_diag_sq = (enclose_x2 - enclose_x1) ** 2 + (enclose_y2 - enclose_y1) ** 2
    
    # Aspect ratio term
    pred_w = pred_boxes[:, 2] - pred_boxes[:, 0]
    pred_h = pred_boxes[:, 3] - pred_boxes[:, 1]
    gt_w = gt_boxes[:, 2] - gt_boxes[:, 0]
    gt_h = gt_boxes[:, 3] - gt_boxes[:, 1]
    
    # v measures aspect ratio consistency
    v = (4 / (torch.pi ** 2)) * torch.pow(
        torch.atan(gt_w / (gt_h + 1e-7)) - torch.atan(pred_w / (pred_h + 1e-7)), 2
    )
    
    # α is a trade-off parameter
    with torch.no_grad():
        alpha = v / (1 - iou + v + 1e-7)
    
    # CIoU
    ciou = iou - center_dist_sq / (enclose_diag_sq + 1e-7) - alpha * v
    
    return (1 - ciou).mean()


def focal_loss(pred_logits, gt_labels, alpha=0.25, gamma=2.0):
    """
    Focal Loss for handling class imbalance in object detection.
    
    Down-weights easy examples, focuses on hard ones.
    FL = -α * (1-p)^γ * log(p)
    
    Used in RetinaNet and other one-stage detectors.
    
    Args:
        pred_logits: (N, num_classes) raw logits from model
        gt_labels: (N,) ground truth class indices
        alpha: Class weight (typically 0.25)
        gamma: Focusing parameter (typically 2.0)
    
    Returns:
        Mean focal loss
    """
    ce_loss = nn.functional.cross_entropy(pred_logits, gt_labels, reduction='none')
    pt = torch.exp(-ce_loss)  # probability of correct class
    focal_weight = alpha * (1 - pt) ** gamma
    return (focal_weight * ce_loss).mean()


def binary_focal_loss(pred_logits, gt_labels, alpha=0.25, gamma=2.0):
    """
    Binary Focal Loss for objectness prediction.
    
    Args:
        pred_logits: (N,) raw logits (before sigmoid)
        gt_labels: (N,) binary labels (0 or 1)
        alpha: Class weight
        gamma: Focusing parameter
    
    Returns:
        Mean binary focal loss
    """
    bce_loss = nn.functional.binary_cross_entropy_with_logits(
        pred_logits, gt_labels.float(), reduction='none'
    )
    pt = torch.exp(-bce_loss)
    focal_weight = alpha * (1 - pt) ** gamma
    return (focal_weight * bce_loss).mean()


def compute_iou_matrix(pred_boxes, gt_boxes):
    """
    Compute IoU between all pairs of pred and gt boxes.
    
    Args:
        pred_boxes: (N, 4) predicted boxes
        gt_boxes: (M, 4) ground truth boxes
    
    Returns:
        IoU matrix of shape (N, M)
    """
    N = pred_boxes.shape[0]
    M = gt_boxes.shape[0]
    
    # Expand dimensions for broadcasting
    pred_boxes = pred_boxes.unsqueeze(1)  # (N, 1, 4)
    gt_boxes = gt_boxes.unsqueeze(0)      # (1, M, 4)
    
    # Intersection
    inter_x1 = torch.max(pred_boxes[..., 0], gt_boxes[..., 0])
    inter_y1 = torch.max(pred_boxes[..., 1], gt_boxes[..., 1])
    inter_x2 = torch.min(pred_boxes[..., 2], gt_boxes[..., 2])
    inter_y2 = torch.min(pred_boxes[..., 3], gt_boxes[..., 3])
    
    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * \
                 torch.clamp(inter_y2 - inter_y1, min=0)
    
    # Areas
    pred_area = (pred_boxes[..., 2] - pred_boxes[..., 0]) * \
                (pred_boxes[..., 3] - pred_boxes[..., 1])
    gt_area = (gt_boxes[..., 2] - gt_boxes[..., 0]) * \
              (gt_boxes[..., 3] - gt_boxes[..., 1])
    
    union_area = pred_area + gt_area - inter_area
    
    return inter_area / (union_area + 1e-7)


def match_anchors_to_gt(pred_boxes, gt_boxes, gt_labels,
                        pos_iou_threshold=0.5, neg_iou_threshold=0.3):
    """
    Match predicted boxes (anchors) to ground truth for loss computation.
    
    Matching is based on IoU, NOT class (class is what we're learning).
    
    Args:
        pred_boxes: (N, 4) predicted/anchor boxes
        gt_boxes: (M, 4) ground truth boxes
        gt_labels: (M,) ground truth class labels
        pos_iou_threshold: IoU >= this → positive (matched)
        neg_iou_threshold: IoU < this → negative (background)
    
    Returns:
        Dictionary with:
            - positive_mask: (N,) boolean mask for positive anchors
            - negative_mask: (N,) boolean mask for negative anchors
            - matched_gt_boxes: (N, 4) GT box for each anchor (only valid for positives)
            - matched_gt_labels: (N,) GT label for each anchor (only valid for positives)
    """
    num_preds = pred_boxes.shape[0]
    device = pred_boxes.device
    
    if len(gt_boxes) == 0:
        # No ground truth - all anchors are negative
        return {
            'positive_mask': torch.zeros(num_preds, dtype=torch.bool, device=device),
            'negative_mask': torch.ones(num_preds, dtype=torch.bool, device=device),
            'matched_gt_boxes': torch.zeros(num_preds, 4, device=device),
            'matched_gt_labels': torch.zeros(num_preds, dtype=torch.long, device=device)
        }
    
    # Compute IoU matrix (N x M)
    iou_matrix = compute_iou_matrix(pred_boxes, gt_boxes)
    
    # Find best GT for each prediction
    max_ious, matched_gt_indices = iou_matrix.max(dim=1)
    
    # Classify anchors
    positive_mask = max_ious >= pos_iou_threshold
    negative_mask = max_ious < neg_iou_threshold
    # Anchors between thresholds are ignored
    
    # Get matched GT boxes and labels
    matched_gt_boxes = gt_boxes[matched_gt_indices]
    matched_gt_labels = gt_labels[matched_gt_indices]
    
    return {
        'positive_mask': positive_mask,
        'negative_mask': negative_mask,
        'matched_gt_boxes': matched_gt_boxes,
        'matched_gt_labels': matched_gt_labels,
        'max_ious': max_ious
    }


def detection_loss(pred_boxes, pred_class_logits, pred_objectness,
                   gt_boxes, gt_labels,
                   pos_iou_threshold=0.5, neg_iou_threshold=0.3,
                   lambda_loc=5.0, lambda_cls=1.0, lambda_obj=1.0,
                   box_loss_type='giou', use_focal_loss=False):
    """
    Complete detection loss combining localization, classification, and objectness.
    
    Pipeline:
    1. Match predictions to GT based on IoU (not class!)
    2. Compute localization loss for positive (matched) predictions
    3. Compute classification loss for positive predictions
    4. Compute objectness loss for positive (target=1) and negative (target=0)
    
    Args:
        pred_boxes: (N, 4) predicted boxes
        pred_class_logits: (N, num_classes) class logits
        pred_objectness: (N,) objectness logits
        gt_boxes: (M, 4) ground truth boxes
        gt_labels: (M,) ground truth class labels
        pos_iou_threshold: IoU threshold for positive matching
        neg_iou_threshold: IoU threshold for negative matching
        lambda_loc: Weight for localization loss
        lambda_cls: Weight for classification loss
        lambda_obj: Weight for objectness loss
        box_loss_type: 'smooth_l1', 'iou', 'giou', 'diou', or 'ciou'
        use_focal_loss: Whether to use focal loss for classification
    
    Returns:
        Tuple of (total_loss, loss_dict with individual components)
    """
    device = pred_boxes.device
    
    # Step 1: Match predictions to GT
    matches = match_anchors_to_gt(
        pred_boxes, gt_boxes, gt_labels,
        pos_iou_threshold, neg_iou_threshold
    )
    
    positive_mask = matches['positive_mask']
    negative_mask = matches['negative_mask']
    matched_gt_boxes = matches['matched_gt_boxes']
    matched_gt_labels = matches['matched_gt_labels']
    
    num_positives = positive_mask.sum().item()
    
    # Step 2: Localization loss (only for positives)
    if num_positives > 0:
        pos_pred_boxes = pred_boxes[positive_mask]
        pos_gt_boxes = matched_gt_boxes[positive_mask]
        
        if box_loss_type == 'smooth_l1':
            loc_loss = smooth_l1_loss(pos_pred_boxes, pos_gt_boxes)
        elif box_loss_type == 'iou':
            loc_loss = iou_loss(pos_pred_boxes, pos_gt_boxes)
        elif box_loss_type == 'giou':
            loc_loss = giou_loss(pos_pred_boxes, pos_gt_boxes)
        elif box_loss_type == 'diou':
            loc_loss = diou_loss(pos_pred_boxes, pos_gt_boxes)
        elif box_loss_type == 'ciou':
            loc_loss = ciou_loss(pos_pred_boxes, pos_gt_boxes)
        else:
            raise ValueError(f"Unknown box_loss_type: {box_loss_type}")
    else:
        loc_loss = torch.tensor(0.0, device=device)
    
    # Step 3: Classification loss (only for positives)
    if num_positives > 0:
        pos_pred_logits = pred_class_logits[positive_mask]
        pos_gt_labels = matched_gt_labels[positive_mask]
        
        if use_focal_loss:
            cls_loss = focal_loss(pos_pred_logits, pos_gt_labels)
        else:
            cls_loss = nn.functional.cross_entropy(pos_pred_logits, pos_gt_labels)
    else:
        cls_loss = torch.tensor(0.0, device=device)
    
    # Step 4: Objectness loss (positives → 1, negatives → 0)
    valid_mask = positive_mask | negative_mask
    if valid_mask.sum() > 0:
        obj_targets = torch.zeros_like(pred_objectness)
        obj_targets[positive_mask] = 1.0
        
        obj_loss = nn.functional.binary_cross_entropy_with_logits(
            pred_objectness[valid_mask],
            obj_targets[valid_mask]
        )
    else:
        obj_loss = torch.tensor(0.0, device=device)
    
    # Total loss
    total_loss = lambda_loc * loc_loss + lambda_cls * cls_loss + lambda_obj * obj_loss
    
    loss_dict = {
        'total_loss': total_loss.item(),
        'loc_loss': loc_loss.item() if isinstance(loc_loss, torch.Tensor) else loc_loss,
        'cls_loss': cls_loss.item() if isinstance(cls_loss, torch.Tensor) else cls_loss,
        'obj_loss': obj_loss.item() if isinstance(obj_loss, torch.Tensor) else obj_loss,
        'num_positives': num_positives
    }
    
    return total_loss, loss_dict



import albumentations as A
import cv2

# If your boxes are YOLO format normalized: (x_center, y_center, w, h)
# set format="yolo". If boxes are pixel xyxy: format="pascal_voc".
train_tfms = A.Compose(
    [
        # --- Geometry (moderate) ---
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05, scale_limit=0.15, rotate_limit=7,
            border_mode=cv2.BORDER_CONSTANT, value=0, p=0.6
        ),
        A.Perspective(scale=(0.02, 0.06), keep_size=True, p=0.15),

        # --- Lighting / color ---
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.7),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=18, val_shift_limit=12, p=0.35),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.15),

        # Shadows / glare-ish effects (use carefully)
        A.RandomShadow(p=0.25),
        A.RandomSunFlare(p=0.10),

        # --- Blur / noise / compression ---
        A.OneOf(
            [
                A.MotionBlur(blur_limit=7),
                A.GaussianBlur(blur_limit=7),
            ],
            p=0.25
        ),
        A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.2),
        A.ImageCompression(quality_lower=40, quality_upper=95, p=0.25),

        # --- Occlusion ---
        A.CoarseDropout(
            max_holes=12, max_height=0.12, max_width=0.12,
            min_holes=1, fill_value=0, p=0.25
        ),
    ],
    bbox_params=A.BboxParams(
        format="yolo",          # or "pascal_voc"
        label_fields=["labels"],
        min_visibility=0.25
    ),
)

# Usage:
# augmented = train_tfms(image=image, bboxes=bboxes, labels=labels)
# image_aug = augmented["image"]
# bboxes_aug = augmented["bboxes"]
# labels_aug = augmented["labels"]




import torch

def save_checkpoint(path, model, optimizer, scheduler=None, scaler=None,
                    epoch=0, global_step=0, extra=None):
    ckpt = {
        "epoch": epoch,
        "global_step": global_step,

        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,

        # Optional but useful metadata
        "extra": extra or {},

        # Optional: exact resume reproducibility
        "rng_state_cpu": torch.get_rng_state(),
        "rng_state_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    torch.save(ckpt, path)



    import torch

def load_checkpoint(path, model, optimizer, scheduler=None, scaler=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)

    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])

    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])

    if scaler is not None and ckpt.get("scaler_state") is not None:
        scaler.load_state_dict(ckpt["scaler_state"])

    # Optional: restore RNG states for exact continuation
    if "rng_state_cpu" in ckpt:
        torch.set_rng_state(ckpt["rng_state_cpu"])
    if torch.cuda.is_available() and ckpt.get("rng_state_cuda") is not None:
        torch.cuda.set_rng_state_all(ckpt["rng_state_cuda"])

    epoch = ckpt.get("epoch", 0)
    global_step = ckpt.get("global_step", 0)
    extra = ckpt.get("extra", {})
    return epoch, global_step, extra