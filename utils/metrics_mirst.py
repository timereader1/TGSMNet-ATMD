import numpy as np
import torch
from skimage import measure
from sklearn.metrics import auc

class AlignedMetricTracker:
    def __init__(self, threshold_eval=0.5):
        self.Th_Seg = np.array([0, 1e-20, 1e-10, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1,
                                0.2, 0.3, .35, 0.4, .45, 0.5, .55, 0.6, .65, 0.7, 0.8, 0.85,
                                0.9, 0.95, 0.99, 1])
        self.num_thresholds = len(self.Th_Seg)
        self.threshold_eval = threshold_eval

        self.seq_stats = {}
        self.total_inter = 0
        self.total_union = 0

    def reset(self):
        self.seq_stats = {}
        self.total_inter = 0
        self.total_union = 0

    def _shooting_rules(self, pred_prob, centroid, threshold):
        output_one = np.zeros_like(pred_prob)
        output_one[pred_prob >= threshold] = 1

        labelimage = measure.label(centroid, connectivity=2)
        props = measure.regionprops(labelimage, intensity_image=centroid)

        TgtNum = len(props)
        TrueNum = 0
        FalseNum = 0

        LocLen1 = 1
        LocLen2 = 4

        Box2_map = np.ones_like(output_one)

        for i_tgt in range(len(props)):
            True_flag = 0
            pixel_coords = props[i_tgt].coords
            for i_pixel in pixel_coords:
                r, c = i_pixel[0], i_pixel[1]
                Box2_map[r - LocLen2:r + LocLen2 + 1, c - LocLen2:c + LocLen2 + 1] = 0
                Tgt_area = output_one[r - LocLen1:r + LocLen1 + 1, c - LocLen1:c + LocLen1 + 1]
                if Tgt_area.sum() >= 1:
                    True_flag = 1
            if True_flag == 1:
                TrueNum += 1

        False_output_one = output_one * Box2_map
        FalseNum = np.count_nonzero(False_output_one)

        return FalseNum, TrueNum, TgtNum

    def _shooting_rules_all_thresholds(self, pred_prob, centroid):
        thresholds = self.Th_Seg.astype(pred_prob.dtype, copy=False)
        outputs = pred_prob[np.newaxis, ...] >= thresholds[:, np.newaxis, np.newaxis]
        labelimage = measure.label(centroid, connectivity=2)
        props = measure.regionprops(labelimage)

        true_counts = np.zeros(self.num_thresholds)
        box2_map = np.ones_like(pred_prob, dtype=bool)

        for prop in props:
            detected = np.zeros(self.num_thresholds, dtype=bool)
            for r, c in prop.coords:
                box2_map[r - 4:r + 5, c - 4:c + 5] = False
                detected |= outputs[:, r - 1:r + 2, c - 1:c + 2].any(axis=(1, 2))
            true_counts += detected

        false_counts = np.count_nonzero(
            outputs & box2_map[np.newaxis, ...], axis=(1, 2)
        )
        target_counts = np.full(self.num_thresholds, len(props), dtype=float)
        return false_counts, true_counts, target_counts

    def update(self, pred_probs, targets, centroids, seq_name):
        if torch.is_tensor(pred_probs):
            pred_probs = pred_probs.detach().cpu().numpy()
        if torch.is_tensor(targets):
            targets = targets.detach().cpu().numpy()
        if torch.is_tensor(centroids):
            centroids = centroids.detach().cpu().numpy()

        if pred_probs.ndim == 2:
            pred_probs = pred_probs[np.newaxis, ...]
            targets = targets[np.newaxis, ...]
            centroids = centroids[np.newaxis, ...]

        T, H, W = pred_probs.shape

        if seq_name not in self.seq_stats:
            self.seq_stats[seq_name] = {
                'FalseNumAll': np.zeros(self.num_thresholds),
                'TrueNumAll': np.zeros(self.num_thresholds),
                'TgtNumAll': np.zeros(self.num_thresholds),
                'pixelsNumber': 0
            }

        pred_choice_mid = (pred_probs > self.threshold_eval).astype(float)
        self.total_inter += np.sum(pred_choice_mid * targets)
        self.total_union += ((pred_choice_mid + targets) > 0).astype(float).sum()

        for t in range(T):
            img_prob = pred_probs[t]
            img_centroid = centroids[t]

            self.seq_stats[seq_name]['pixelsNumber'] += (H * W)
            false_counts, true_counts, target_counts = self._shooting_rules_all_thresholds(
                img_prob, img_centroid
            )
            self.seq_stats[seq_name]['FalseNumAll'] += false_counts
            self.seq_stats[seq_name]['TrueNumAll'] += true_counts
            self.seq_stats[seq_name]['TgtNumAll'] += target_counts

    def get_results(self):
        seq_names = list(self.seq_stats.keys())
        num_seqs = len(seq_names)

        FalseNumAll = np.zeros((num_seqs, self.num_thresholds))
        TrueNumAll = np.zeros((num_seqs, self.num_thresholds))
        TgtNumAll = np.zeros((num_seqs, self.num_thresholds))
        pixelsNumber = np.zeros(num_seqs)

        for idx, name in enumerate(seq_names):
            stats = self.seq_stats[name]
            FalseNumAll[idx, :] = stats['FalseNumAll']
            TrueNumAll[idx, :] = stats['TrueNumAll']
            TgtNumAll[idx, :] = stats['TgtNumAll']
            pixelsNumber[idx] = stats['pixelsNumber']

        low_snr = [7, 13, 14, 15, 16, 17, 18, 19]
        high_snr = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12]

        results_str = []

        if num_seqs > max(low_snr):
            Pd_L = np.sum(TrueNumAll[low_snr, :], axis=0) / (np.sum(TgtNumAll[low_snr, :], axis=0) + 1e-12)
            Fa_L = np.sum(FalseNumAll[low_snr, :], axis=0) / (pixelsNumber[low_snr].sum() + 1e-12)
            auc_L = auc(Fa_L, Pd_L)
        else:
            auc_L = -1.0

        if num_seqs > max(high_snr):
            Pd_H = np.sum(TrueNumAll[high_snr, :], axis=0) / (np.sum(TgtNumAll[high_snr, :], axis=0) + 1e-12)
            Fa_H = np.sum(FalseNumAll[high_snr, :], axis=0) / (pixelsNumber[high_snr].sum() + 1e-12)
            auc_H = auc(Fa_H, Pd_H)
        else:
            auc_H = -1.0

        Pd_all = np.sum(TrueNumAll[:, :], axis=0) / (np.sum(TgtNumAll[:, :], axis=0) + 1e-12)
        Fa_all = np.sum(FalseNumAll[:, :], axis=0) / (pixelsNumber.sum() + 1e-12)
        auc_all = auc(Fa_all, Pd_all)

        mIoU = self.total_inter / (self.total_union + 1e-12)

        eval_idx = (np.abs(self.Th_Seg - self.threshold_eval)).argmin()
        pd_at_eval = Pd_all[eval_idx]
        fa_at_eval = Fa_all[eval_idx]

        results_str.append(f"Aggregation over {num_seqs} sequences.")
        results_str.append(f"Low SNR AUC  : {auc_L:.5f}")
        results_str.append(f"High SNR AUC : {auc_H:.5f}")
        results_str.append(f"Total AUC    : {auc_all:.5f}")
        results_str.append(f"mIoU (th={self.threshold_eval}): {mIoU:.5f}")
        results_str.append(f"Pd (th={self.threshold_eval})  : {pd_at_eval:.5f}")
        results_str.append(f"Fa (th={self.threshold_eval})  : {fa_at_eval:.2e}")

        return {
            'mIoU': mIoU,
            'AUC_Total': auc_all,
            'AUC_LowSNR': auc_L,
            'AUC_HighSNR': auc_H,
            'Pd': pd_at_eval,
            'Fa': fa_at_eval,
            'Detailed_Text': "\n".join(results_str),
            # [新增] 完整阈值曲线数据（全局）
            'thresholds': self.Th_Seg.tolist(),
            'Pd_curve': Pd_all.tolist(),
            'Fa_curve': Fa_all.tolist(),
        }
