import math
import pdb

import torch
from loguru import logger
from tqdm import tqdm

from llmc.utils.registry_factory import ALGO_REGISTRY

from .module_utils import FakeQuantLinear
from .tesseraq import TesseraQ


@ALGO_REGISTRY
class CASR(TesseraQ):
    def add_quant_config(self):
        super().add_quant_config()
        special_config = self.quant_config.get('special', {})

        self.total_steps = special_config.get('total_steps', 400)
        self.lr0 = special_config.get('lr', 5e-3)
        self.beta1 = special_config.get('beta1', 0.9)
        self.beta2 = special_config.get('beta2', 0.99)
        self.rho_max = special_config.get('rho_max', 6.0)
        self.nu_commit = special_config.get('nu_commit', 5.0)
        self.delta_rel = special_config.get('delta_rel', 0.5)
        self.use_gate = special_config.get('use_gate', True)
        self.use_hysteresis = special_config.get('use_hysteresis', True)
        self.use_commit_pull = special_config.get('use_commit_pull', True)
        self.use_precond = special_config.get('use_precond', False)

        if self.use_precond:
            raise NotImplementedError(
                'CASR use_precond requires per-layer activation statistics and is '
                'left disabled for the core implementation.'
            )

    def tesseraq_train(self, block):
        self.set_dynamic_tmp_quant(block, on=True)
        self.set_rounding_opt_mode(block, on=True)
        for _, p in block.named_parameters():
            p.requires_grad = False

        self.input['data'] = torch.cat(self.input['data'], dim=0)
        self.ori_out = torch.cat(self.ori_out, dim=0)
        if self.aug_loss:
            self.ori_out2 = torch.cat(self.ori_out2, dim=0)

        fqls = [
            m for _, m in block.named_modules()
            if isinstance(m, FakeQuantLinear)
        ]

        for m in fqls:
            m.buf_rounding.requires_grad = True
            m.register_buffer(
                'buf_round_mom',
                torch.zeros_like(m.buf_rounding, dtype=torch.float32),
            )
            m.register_buffer(
                'buf_round_dir',
                torch.ones_like(m.buf_rounding, dtype=torch.float32),
            )

        _, params_s = self.get_rounding_parameters(block)
        opt_s = None
        if self.optimize_scale and len(params_s) > 0:
            for p in params_s:
                p.requires_grad = True
            opt_s = torch.optim.Adam(
                params_s,
                lr=self.scale_lr or self.lr0,
                weight_decay=1e-4,
            )

        with torch.no_grad():
            with torch.cuda.amp.autocast():
                loss_prev = self.get_tesseraq_loss(
                    block, self.input['data'][:4], self.ori_out[:4]
                )
                logger.info(
                    'Before CASR, the reconstruction loss: {}'.format(loss_prev.item())
                )

        with torch.enable_grad():
            for t in tqdm(range(self.total_steps)):
                phi = t / self.total_steps
                lr = self.lr0 * (1 - phi)
                rho = self.rho_max * phi
                eta = (2 * self.nu_commit / self.total_steps) * phi

                indices = torch.randperm(self.input['data'].shape[0])[: self.batch_size]

                with self.traincast():
                    target2 = self.ori_out2[indices] if self.aug_loss else None
                    loss = self.get_tesseraq_loss(
                        block,
                        self.input['data'][indices],
                        self.ori_out[indices],
                        target2,
                    )

                if not math.isfinite(loss.item()):
                    logger.info('Loss is NAN, stopping training')
                    pdb.set_trace()

                if opt_s is not None:
                    opt_s.zero_grad()
                for m in fqls:
                    m.buf_rounding.grad = None

                loss.backward()

                with torch.no_grad():
                    for m in fqls:
                        if m.buf_rounding.grad is None:
                            raise RuntimeError('CASR expected buf_rounding.grad to exist.')

                        g = m.buf_rounding.grad.float()
                        mom = m.buf_round_mom
                        c = self.beta1 * mom + (1 - self.beta1) * g

                        prop = -c.sign()
                        if self.use_hysteresis:
                            delta = self.delta_rel * c.abs().mean()
                            flip = (prop != m.buf_round_dir) & (c.abs() > delta)
                            m.buf_round_dir.copy_(torch.where(flip, prop, m.buf_round_dir))
                        else:
                            m.buf_round_dir.copy_(prop)

                        alpha = self.sigmoid(m.buf_rounding).float()
                        kappa = (2 * alpha - 1).abs()
                        if self.use_gate:
                            gate = (1 - kappa).clamp_min(0).pow(rho)
                        else:
                            gate = 1.0

                        step = lr * gate * m.buf_round_dir
                        m.buf_rounding.add_(step.to(m.buf_rounding.dtype))
                        if self.use_commit_pull:
                            pull = eta * m.buf_rounding.sign()
                            m.buf_rounding.add_(pull.to(m.buf_rounding.dtype))

                        mom.mul_(self.beta2).add_(g, alpha=1 - self.beta2)

                if opt_s is not None:
                    opt_s.step()

        for m in fqls:
            m.buf_rounding.requires_grad = False
            m.buf_rounding = 100 * m.buf_rounding.sign()
            delattr(m, 'buf_round_mom')
            delattr(m, 'buf_round_dir')

        for p in params_s:
            p.requires_grad = False
        del opt_s

        with torch.no_grad():
            with torch.cuda.amp.autocast():
                loss_now = self.get_tesseraq_loss(
                    block, self.input['data'][:4], self.ori_out[:4]
                )
                self.low_now = loss_now.item()
                logger.info(
                    'After CASR, the reconstruction loss: {}'.format(loss_now.item())
                )

        self.input['data'] = list(
            torch.split(self.input['data'], split_size_or_sections=1, dim=0)
        )
        self.ori_out = list(torch.split(self.ori_out, split_size_or_sections=1, dim=0))
        if self.aug_loss:
            self.ori_out2 = list(
                torch.split(self.ori_out2, split_size_or_sections=1, dim=0)
            )
