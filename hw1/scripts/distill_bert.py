import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import Trainer

class DistillLoss(nn.Module):
    def __init__(self, temperature=2.0, alpha=0.5):
        super().__init__()
        self.tau = temperature
        self.alpha = alpha
        self.kl_loss = nn.KLDivLoss(reduction="batchmean", log_target=True)
        self.ce_loss = nn.CrossEntropyLoss()
        
        
    def forward(self, student_logits, teacher_logits, labels):
        _, _, vocab_size = student_logits.shape
        
        valid_mask = (labels != -100)
        
        student_log_proba = F.log_softmax(student_logits / self.tau, dim=-1)
        teacher_log_proba = F.log_softmax(teacher_logits / self.tau, dim=-1)
        
        kl_loss= self.kl_loss(student_log_proba[valid_mask], teacher_log_proba[valid_mask])
        
        kl_loss = kl_loss * (self.tau ** 2)
        
        ce_loss = self.ce_loss(student_logits[valid_mask], labels[valid_mask])
        
        total_loss = self.alpha * kl_loss + (1 - self.alpha) * ce_loss
        
        return total_loss

class DistillTrainer(Trainer):
    def __init__(self, teacher=None, temperature=3.0, alpha=0.5, **kwargs):
        super().__init__(**kwargs)
        self.teacher = teacher        
        self.loss = DistillLoss(temperature=temperature, alpha=alpha)

        
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        self.teacher.eval()

        labels = inputs["labels"]
        
        student_out = model(**inputs)
        student_logits = student_out.logits
        
        with torch.no_grad():
            teacher_out= self.teacher(**inputs)
            teacher_logits = teacher_out.logits
        
        loss = self.loss(student_logits, teacher_logits, labels)
        
        return (loss, student_out) if return_outputs else loss