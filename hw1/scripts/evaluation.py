from seqeval.metrics import f1_score
import numpy as np

LABEL_NAMES = ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC', 'B-MISC', 'I-MISC']

def evaluator(x):
    pred_proba, labels = x
    pred = np.argmax(pred_proba, axis=-1)

    not_mask_preds = []
    not_mask_labels = []
    
    for pred, label in zip(pred, labels):
        mask = label != -100

        not_mask_preds.append([LABEL_NAMES[p] for p in pred[mask]])
        not_mask_labels.append([LABEL_NAMES[l] for l in label[mask]])
    
    score = f1_score(not_mask_preds, not_mask_labels)
    
    return {"f1": score}