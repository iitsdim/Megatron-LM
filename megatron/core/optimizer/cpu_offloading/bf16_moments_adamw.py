"""P0 mixed precision CPU AdamW: fp32 master params + bf16 exp_avg/exp_avg_sq moments.

Keeps the fp32 master (so small lr updates accumulate, unlike full-bf16 which stalls),
but stores the two Adam moments in bf16 -> ~12 B/param vs fp32's 16 (~25% host-RAM saving).
Forces the single-tensor step path (foreach/fused off) so mixed fp32-param/bf16-state dtype
is handled by standard torch ops. Used as HybridDeviceOptimizer cpu_optimizer_cls when
CPU_MOMENTS_BF16=1 (param_update_in_fp32 stays True for the fp32 master).
"""
import torch


class Bf16MomentsAdamW(torch.optim.AdamW):
    def __init__(self, *args, **kwargs):
        kwargs["fused"] = False
        kwargs["foreach"] = False
        kwargs["capturable"] = False
        super().__init__(*args, **kwargs)

    @torch.no_grad()
    def step(self, closure=None):
        # bf16 moments require bf16 grad for lerp_/addcmul_; fp32 master still
        # accumulates the update via addcdiv_ (inputs promoted to fp32).
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None and p.grad.dtype != torch.bfloat16:
                    p.grad_dtype = None  # allow bf16 grad on fp32 master (and fp32 re-staging)
                    p.grad = p.grad.to(torch.bfloat16)
        return super().step(closure)

    def _init_group(self, group, params_with_grad, grads, exp_avgs, exp_avg_sqs,
                    max_exp_avg_sqs, state_steps):
        group["fused"] = False
        group["foreach"] = False
        super()._init_group(group, params_with_grad, grads, exp_avgs, exp_avg_sqs,
                            max_exp_avg_sqs, state_steps)
        for p in params_with_grad:
            st = self.state[p]
            if st["exp_avg"].dtype != torch.bfloat16:
                st["exp_avg"] = st["exp_avg"].to(torch.bfloat16)
                st["exp_avg_sq"] = st["exp_avg_sq"].to(torch.bfloat16)
        exp_avgs.clear()
        exp_avg_sqs.clear()
        for p in params_with_grad:
            exp_avgs.append(self.state[p]["exp_avg"])
            exp_avg_sqs.append(self.state[p]["exp_avg_sq"])