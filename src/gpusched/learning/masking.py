"""Cum 2 - T2.4 | Masked categorical | Cam nang: phieu B2 | Spec: TR12, TR13 | Test: TST15

TODO(C2):
  [ ] logit khong hop le = -inf TRUOC softmax; entropy CHI tren hanh dong hop le.
  [ ] Khong con action hop le => raise (Gate/mask phai chan truoc - MASK06).
  [ ] sample(generator rieng tu policy_seed) cho training; argmax cho validation/test (tat dinh).
"""


def masked_distribution(logits, mask):
    raise NotImplementedError("TODO(C2) T2.4")
