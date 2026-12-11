"""Cum 4 - T4.1 | Bon baseline chinh thuc | Cam nang: phieu A5 | Spec: S11, EV01 | Test: D2, TST16
Adapter hai buoc (SELECT_CLUSTER -> ALLOCATE, khong Forward) DA CO o base.py; chi viet choose_placement.

TODO(C4):
  [ ] RandomValid: chon deu tu eligible_list(d) bang self.rng (seed = seeds.baseline_seed). Dung cho calibration (Cum 5).
  [ ] FirstFit: phan tu dau cua eligible_list(d) (thu tu (cluster_id, node_id) tang).
  [ ] BestFit: min (gpu_free - gpu_req) tren eligible; hoa => (cluster_id, node_id) nho nhat (D2).
  [ ] RoundRobinBestFit: duyet cluster tu con tro, bo cluster khong co node hop le, BestFit trong cluster dau tien hop le;
      cap nhat con tro DUNG MOT LAN trong choose_placement (khong o ALLOCATE); reset() dat con tro = 0.
"""
from __future__ import annotations

from .base import BaselineScheduler, Placement


class RandomValid(BaselineScheduler):
    name = "random_valid"

    def choose_placement(self, d) -> Placement:
        eligible = self.eligible_list(d)
        return self.rng.choice(eligible)


class FirstFit(BaselineScheduler):
    name = "first_fit"

    def choose_placement(self, d) -> Placement:
        eligible = self.eligible_list(d)
        return eligible[0]


class BestFit(BaselineScheduler):
    name = "best_fit"

    def choose_placement(self, d) -> Placement:
        gpu_req, _, _ = self.job_raw(d)

        def placement_key(placement: Placement) -> tuple[int, int, int]:
            cluster, node = placement
            gpu_free, _, _ = self.free_raw(d, cluster, node)
            return gpu_free - gpu_req, cluster, node

        return min(self.eligible_list(d), key = placement_key)



class RoundRobinBestFit(BaselineScheduler):
    name = "rr_best_fit"

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self.pointer = 0

    def choose_placement(self, d) -> Placement:
        num_cluster = len(d.eligible_nodes)

        for offset in  range(num_cluster):
            cluster = (self.pointer + offset) % num_cluster
            eligible_nodes = [
                node for node, eligible in enumerate(d.eligible_nodes[cluster])
                if eligible
            ]
            if not eligible_nodes:
                continue
            node = min(
                eligible_nodes,
                key=lambda node :(self.free_raw(d, cluster, node)[0], node),
            )
            self.pointer = (cluster + 1) % num_cluster
            return cluster, node

        raise RuntimeError("RoundRobinBestFit: no eligible placement")


ALL_BASELINES = (RandomValid, FirstFit, BestFit, RoundRobinBestFit)
