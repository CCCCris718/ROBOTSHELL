import torch
import time
import torch.optim as optim
from collections import OrderedDict
from utils.utils import print_current_loss
from os.path import join as pjoin

from diffusers import  DDPMScheduler
from torch.utils.tensorboard import SummaryWriter
import time
import sys
import os
from torch.optim.lr_scheduler import ExponentialLR

class DDPMTrainer(object):

    def __init__(self, args, model,accelerator, model_ema=None):
        self.opt = args
        self.accelerator = accelerator
        self.device = self.accelerator.device
        self.model = model
        self.diffusion_steps = args.diffusion_steps
        self.noise_scheduler = DDPMScheduler(num_train_timesteps= self.diffusion_steps,
            beta_schedule=args.beta_schedule,
            variance_type="fixed_small",
            prediction_type= args.prediction_type,
            clip_sample=False)
        self.model_ema = model_ema
        if args.is_train:
            self.mse_criterion = torch.nn.MSELoss(reduction='none')
        
        # Physics / text alignment loss weights (from args)
        self.physics_loss_weight = getattr(args, 'physics_loss_weight', 0.1)
        self.text_loss_weight = getattr(args, 'text_loss_weight', 0.1)
        accelerator.print(f'Physics alignment loss weight: {self.physics_loss_weight}')
        accelerator.print(f'Text alignment loss weight: {self.text_loss_weight}')

        # Enable rotation smoothness loss only for Transformer models
        self.use_rotation_smooth_loss = hasattr(args, 'model_type') and args.model_type == 'transformer'
        if self.use_rotation_smooth_loss:
            accelerator.print('[INFO] Rotation smoothness loss enabled for Transformer model')

        accelerator.print('Diffusion_config:\n',self.noise_scheduler.config)

        if self.accelerator.is_main_process:
            starttime = time.strftime("%Y-%m-%d_%H:%M:%S")
            print("Start experiment:", starttime)
            self.writer = SummaryWriter(log_dir=pjoin(args.save_root,'logs_')+starttime[:16],comment=starttime[:16],flush_secs=60)  # Named by experiment timestamp
        self.accelerator.wait_for_everyone()

        self.use_projection_heads = hasattr(self.model, 'unet') and hasattr(getattr(self.model, 'unet', None), 'physics_head')

        # 文本对齐目标侧：独立 MoCLIP 仅用 encode_text 得到句子嵌入 [B,768]，冻结、不反传
        self.moclip_teacher = None
        self.text_align_proj = None  # 1024 -> 768，预测侧投影到 MoCLIP 空间
        moclip_path = getattr(args, 'moclip_teacher_path', '') or ''
        if moclip_path and self.use_projection_heads:
            from eval import MoCLIPEvaluatorWrapper
            opt_teacher = type('Opt', (), {'evaluator_dir': moclip_path, 'device': self.device, 'dataset_name': 'robot'})()
            self.moclip_teacher = MoCLIPEvaluatorWrapper(opt_teacher).model
            self.moclip_teacher.eval()
            for p in self.moclip_teacher.parameters():
                p.requires_grad = False
            self.text_align_proj = torch.nn.Linear(1024, 768)
            accelerator.print('[INFO] MoCLIP loaded for text alignment target only (encode_text), frozen')

        # For Transformer models, use get_optim_groups to properly separate
        # decay/no_decay parameters (biases, LayerNorm, positional embeddings should not decay)
        model_type = getattr(args, 'model_type', 'unet')
        if model_type == 'transformer' and hasattr(self.model, 'get_optim_groups'):
            optim_groups = self.model.get_optim_groups(weight_decay=self.opt.weight_decay)
            params = list(optim_groups)
            if self.text_align_proj is not None:
                params.append({'params': self.text_align_proj.parameters()})
            self.optimizer = optim.AdamW(params, lr=self.opt.lr)
            accelerator.print('[INFO] Transformer: using get_optim_groups() for proper weight decay separation')
        else:
            params = list(self.model.parameters())
            if self.text_align_proj is not None:
                params += list(self.text_align_proj.parameters())
            self.optimizer = optim.AdamW(params, lr=self.opt.lr, weight_decay=self.opt.weight_decay)
        self.scheduler = ExponentialLR(self.optimizer, gamma=args.decay_rate) if args.decay_rate>0 else None

    @staticmethod
    def zero_grad(opt_list):
        for opt in opt_list:
            opt.zero_grad()

    def clip_norm(self,network_list):
        for network in network_list:
            self.accelerator.clip_grad_norm_(network.parameters(), self.opt.clip_grad_norm) # 0.5 -> 1

    @staticmethod
    def step(opt_list):
        for opt in opt_list:
            opt.step()

    def forward(self, batch_data):
        caption, motions, m_lens = batch_data
        motions = motions.detach().float()

        x_start = motions
        B, T = x_start.shape[:2]
        cur_len = torch.LongTensor([min(T, m_len) for m_len in  m_lens]).to(self.device)
        self.src_mask = self.generate_src_mask(T, cur_len).to(x_start.device)

        # 物理对齐 - 目标侧：从干净 motion x_start 按固定索引抽出 29 维物理量（字典，后续拼成 [B,T,29]）
        # 预测侧在 model forward 里取 physics 头输出 [B,T',29]。两方在 backward_G 中时间对齐后做加权 MSE。
        self.physics_target = self.extract_physics_info(x_start) if self.use_projection_heads else None

        # 1. Sample noise that we'll add to the motion
        real_noise = torch.randn_like(x_start)

        # 2. Sample a random timestep for each motion
        t = torch.randint(0, self.diffusion_steps, (B,), device=self.device)
        self.timesteps = t

        # 3. Add noise to the motion according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        x_t = self.noise_scheduler.add_noise(x_start, real_noise, t)

        # caption 统一为 list（MoCLIP encode_text 与 UNet 需要）
        caption_list = [caption] if isinstance(caption, str) else caption

        # 4. network prediction（有投影头时取 physics；有文本对齐时再取 text_alignment）
        need_text_alignment = self.moclip_teacher is not None
        if self.use_projection_heads:
            out = self.model(x_t, t, text=caption_list, lengths=cur_len,
                             return_physics=True, return_text_alignment=need_text_alignment)
            if need_text_alignment:
                self.prediction, self._physics_features, self._text_alignment = out
            else:
                self.prediction, self._physics_features = out
                self._text_alignment = None
            # 文本对齐 - 目标侧：独立 MoCLIP 对 caption 做句子级编码 [B, 768]，no_grad
            if self.moclip_teacher is not None:
                with torch.no_grad():
                    self.caption_embeddings = self.moclip_teacher.encode_text(raw_text=caption_list)
        else:
            self.prediction = self.model(x_t, t, text=caption_list, lengths=cur_len)
            self._physics_features = self._text_alignment = None
            self.caption_embeddings = None

        if self.opt.prediction_type =='sample':
            self.target = x_start
        elif self.opt.prediction_type == 'epsilon':
            self.target = real_noise
        elif self.opt.prediction_type == 'v_prediction':
            self.target = self.noise_scheduler.get_velocity(x_start, real_noise, t)

    def masked_l2(self, a, b, mask, weights):
        """Compute masked L2 loss for motion reconstruction.
        
        Args:
            a: prediction (B, T, D)
            b: target (B, T, D)
            mask: validity mask (B, T)
            weights: timestep weights (B,)
        """
        # 1. Standard reconstruction loss
        loss = self.mse_criterion(a, b).mean(dim=-1) # (batch_size, motion_length)
        loss = (loss * mask).sum(-1) / mask.sum(-1) # (batch_size, )
        loss_rec = (loss * weights).mean()

        return loss_rec

    def masked_physics_l2(self, pred_physics, target_physics, physics_weights, mask):
        """
        物理对齐损失：按维度加权 MSE，再按时序 mask 只对有效帧聚合。
        pred_physics [B,T',29], target_physics [B,T',29], physics_weights [29], mask [B,T']（有效帧=1）。
        """
        physics_weights = physics_weights.view(1, 1, -1)
        physics_mse = self.mse_criterion(pred_physics, target_physics)
        weighted_physics_mse = physics_mse * physics_weights
        physics_loss_per_frame = weighted_physics_mse.mean(dim=-1)
        valid_frames = mask.sum(dim=-1).clamp(min=1)
        masked_loss = (physics_loss_per_frame * mask).sum(dim=-1) / valid_frames
        return masked_loss.mean()

    def rotation_smoothness_loss(self, pred, target, mask, weights):
        """Compute rotation smoothness loss for root_rot_6d (Transformer only).
        
        This loss penalizes large jumps in root rotation between consecutive frames,
        addressing the discontinuity issue observed in Transformer outputs.
        
        Args:
            pred: prediction (B, T, D) - full 38D features
            target: target (B, T, D) - not used, kept for consistency
            mask: validity mask (B, T)
            weights: timestep weights (B,)
        
        Returns:
            loss_smooth: scalar tensor
        """
        # Extract root_rot_6d (last 6 dimensions of 38D)
        pred_rot = pred[..., 32:38]  # (B, T, 6)
        
        # Compute frame-to-frame differences (velocity)
        diff = pred_rot[:, 1:] - pred_rot[:, :-1]  # (B, T-1, 6)
        
        # Mask for valid transitions (both frames must be valid)
        mask_diff = mask[:, 1:] * mask[:, :-1]  # (B, T-1)
        
        # Use Huber loss to be robust against large jumps while still penalizing them
        # delta=0.1: transitions larger than 0.1 are penalized linearly (not quadratically)
        loss_smooth = torch.nn.functional.huber_loss(
            diff, torch.zeros_like(diff), reduction='none', delta=0.1
        ).mean(dim=-1)  # (B, T-1)
        
        # Apply mask and weights
        loss_smooth = (loss_smooth * mask_diff).sum(-1) / (mask_diff.sum(-1) + 1e-8)  # (B,)
        loss_smooth = (loss_smooth * weights).mean()  # scalar
        
        return loss_smooth

    def backward_G(self):
        loss_logs = OrderedDict({})
        mse_loss_weights = torch.ones_like(self.timesteps).float()

        # Reconstruction loss (always enabled)
        loss_logs['loss_mot_rec'] = self.masked_l2(self.prediction, self.target, self.src_mask, mse_loss_weights)
        self.loss = loss_logs['loss_mot_rec']

        # 物理对齐损失：两方在时间维对齐后做加权 MSE，只对有效帧算 loss。
        # 预测 = physics 头输出 _physics_features [B, T', 29]；目标 = 数据里抽的 29 维 physics_target_tensor [B, T, 29]。
        if getattr(self, 'physics_target', None) is not None and self._physics_features is not None:
            physics_target_tensor, physics_weights = self.get_physics_tensor_and_weights(self.physics_target)
            pred_T = self._physics_features.shape[1]
            target_T = physics_target_tensor.shape[1]
            pred_physics = self._physics_features
            mask_use = self.src_mask

            if pred_T != target_T:
                if pred_T < target_T:
                    physics_target_tensor = torch.nn.functional.interpolate(
                        physics_target_tensor.transpose(1, 2), size=pred_T, mode='linear', align_corners=False
                    ).transpose(1, 2)
                    mask_use = torch.nn.functional.interpolate(
                        self.src_mask.unsqueeze(1).float(), size=pred_T, mode='nearest'
                    ).squeeze(1)
                else:
                    pred_physics = torch.nn.functional.interpolate(
                        self._physics_features.transpose(1, 2), size=target_T, mode='linear', align_corners=False
                    ).transpose(1, 2)
                    mask_use = self.src_mask

            loss_logs['loss_physics_align'] = self.masked_physics_l2(
                pred_physics, physics_target_tensor, physics_weights, mask_use
            )
            self.loss = self.loss + self.physics_loss_weight * loss_logs['loss_physics_align']

        # 文本对齐损失：UNet text_alignment_head [B,1024] 经 text_align_proj -> [B,768]，与 MoCLIP 句子嵌入 [B,768] 做 MSE
        if getattr(self, '_text_alignment', None) is not None and getattr(self, 'caption_embeddings', None) is not None and self.text_align_proj is not None:
            loss_logs['loss_text_align'] = torch.nn.functional.mse_loss(
                self.text_align_proj(self._text_alignment), self.caption_embeddings
            )
            self.loss = self.loss + self.text_loss_weight * loss_logs['loss_text_align']

        return loss_logs

    def update(self):
        self.zero_grad([self.optimizer])
        loss_logs = self.backward_G()
        self.accelerator.backward(self.loss)
        networks = [self.model]
        if self.text_align_proj is not None:
            networks.append(self.text_align_proj)
        self.clip_norm(networks)
        self.step([self.optimizer])

        return loss_logs
    
    def extract_physics_info(self, x_start):
        """
        从干净 motion 中按固定索引抽出 4 类物理量，用于物理对齐的目标侧（不依赖教师）。
        返回字典，每类为 {'data': [B,T,dim], 'weight': float}；由 get_physics_tensor_and_weights 拼成 [B,T,29] 与权重 [29]。

        263D HumanML 约定（4+4+9+12=29 维）：
          分量              索引                    维度  权重
          root_motion       0:1, 1:3, 3:4          4    2.0
          foot_contact      259:263                4    3.0
          joint_velocities  193:196, 214:217, 217:220  9  1.5
          joint_positions   7:13, 55:61            12   1.0
        38D robot 时用另一套索引，同样拼成 29 维。
        """
        B, T, D = x_start.shape
        physics_components = {}
        if D >= 38:
            # 38D robot
            root_vel_xy = x_start[:, :, 29:31]
            root_z = x_start[:, :, 31:32]
            root_rot_6d = x_start[:, :, 32:38]
            physics_components['root_motion'] = {
                'data': torch.cat([root_vel_xy, root_z, root_rot_6d], dim=-1),
                'weight': 2.0,
            }
            foot_contact = x_start[:, :, 0:4]  # 用前 4 维作 proxy
            physics_components['foot_contact'] = {'data': foot_contact, 'weight': 3.0}
            joint_velocities = torch.zeros(B, T, 9, device=x_start.device, dtype=x_start.dtype)
            physics_components['joint_velocities'] = {'data': joint_velocities, 'weight': 1.5}
            joint_positions = x_start[:, :, 10:17]
            physics_components['joint_positions'] = {'data': joint_positions, 'weight': 1.0}
        else:
            # 263D HumanML 等
            root_angular_vel = x_start[:, :, 0:1]
            root_linear_vel = x_start[:, :, 1:3]
            root_height = x_start[:, :, 3:4]
            physics_components['root_motion'] = {
                'data': torch.cat([root_angular_vel, root_linear_vel, root_height], dim=-1),
                'weight': 2.0,
            }
            physics_components['foot_contact'] = {'data': x_start[:, :, 259:263], 'weight': 3.0}
            root_velocity_3d = x_start[:, :, 193:196]
            left_foot_vel = x_start[:, :, 214:217]
            right_foot_vel = x_start[:, :, 217:220]
            physics_components['joint_velocities'] = {
                'data': torch.cat([root_velocity_3d, left_foot_vel, right_foot_vel], dim=-1),
                'weight': 1.5,
            }
            hip_positions = x_start[:, :, 7:13]
            ankle_positions = x_start[:, :, 55:61]
            physics_components['joint_positions'] = {
                'data': torch.cat([hip_positions, ankle_positions], dim=-1),
                'weight': 1.0,
            }
        return physics_components

    def get_physics_tensor_and_weights(self, physics_components):
        """将 extract_physics_info 的字典按固定顺序拼成目标张量与 per-dim 权重。顺序：root_motion, foot_contact, joint_velocities, joint_positions → [B,T,29]，weights [29]。"""
        physics_tensors = []
        physics_weights = []
        for key in ['root_motion', 'foot_contact', 'joint_velocities', 'joint_positions']:
            comp = physics_components[key]
            data = comp['data']
            w = comp['weight']
            physics_tensors.append(data)
            physics_weights.extend([w] * data.shape[-1])
        physics_tensor = torch.cat(physics_tensors, dim=-1)
        physics_weights = torch.tensor(physics_weights, device=physics_tensor.device, dtype=physics_tensor.dtype)
        return physics_tensor, physics_weights

    def generate_src_mask(self, T, length):
        B = len(length)
        device = length.device if hasattr(length, 'device') else None
        src_mask = torch.ones(B, T, device=device)
        for i in range(B):
            L = int(length[i].item()) if hasattr(length[i], 'item') else int(length[i])
            for j in range(L, T):
                src_mask[i, j] = 0
        return src_mask

    def train_mode(self):
        self.model.train()
        if self.model_ema:
            self.model_ema.train()

    def eval_mode(self):
        self.model.eval()
        if self.model_ema:
            self.model_ema.eval()

    def save(self, file_name,total_it):
        state = {
            'opt_encoder': self.optimizer.state_dict(),
            'total_it': total_it,
            'encoder': self.accelerator.unwrap_model(self.model).state_dict(),
        }
        if self.model_ema:
            state["model_ema"] = self.accelerator.unwrap_model(self.model_ema).module.state_dict()
        if self.text_align_proj is not None:
            state['text_align_proj'] = self.accelerator.unwrap_model(self.text_align_proj).state_dict()
        torch.save(state, file_name)
        return

    def load(self, model_dir):
        checkpoint = torch.load(model_dir, map_location=self.device)
        # 兼容 prepare 前后：若被 DDP 包装则 unwrap 再 load
        model = self.accelerator.unwrap_model(self.model)
        model.load_state_dict(checkpoint['encoder'], strict=True)
        if self.model_ema:
            self.accelerator.unwrap_model(self.model_ema).load_state_dict(checkpoint["model_ema"], strict=True)
        if self.text_align_proj is not None and 'text_align_proj' in checkpoint:
            proj = self.accelerator.unwrap_model(self.text_align_proj)
            proj.load_state_dict(checkpoint['text_align_proj'], strict=True)
        try:
            self.optimizer.load_state_dict(checkpoint['opt_encoder'])
        except (ValueError, KeyError) as e:
            self.accelerator.print(
                f'[WARN] Skip loading optimizer state ({e}); continuing with fresh optimizer.'
            )
        return checkpoint.get('total_it', 0)

    def train(self, train_loader):
        
        it = 0
        if self.opt.is_continue:
            # 从原实验目录加载：若有 continue_model_dir 则用其拼接 continue_ckpt，否则用当前 model_dir
            load_dir = getattr(self.opt, 'continue_model_dir', None) or self.opt.model_dir
            if os.path.isabs(self.opt.continue_ckpt):
                model_path = self.opt.continue_ckpt
            else:
                model_path = pjoin(load_dir, self.opt.continue_ckpt)
            it = self.load(model_path)
            self.accelerator.print(f'continue train from  {it} iters in {model_path}')
        start_time = time.time()

        logs = OrderedDict()
        self.dataset = train_loader.dataset
        if self.text_align_proj is not None:
            self.model, self.text_align_proj, self.mse_criterion, self.optimizer, train_loader, self.model_ema = \
                self.accelerator.prepare(self.model, self.text_align_proj, self.mse_criterion, self.optimizer, train_loader, self.model_ema)
        else:
            self.model, self.mse_criterion, self.optimizer, train_loader, self.model_ema = \
                self.accelerator.prepare(self.model, self.mse_criterion, self.optimizer, train_loader, self.model_ema)

        num_epochs = (self.opt.num_train_steps-it)//len(train_loader)  + 1 
        self.accelerator.print(f'need to train for {num_epochs} epochs....')
        
        for epoch in range(0, num_epochs):
            self.train_mode()
            for i, batch_data in enumerate(train_loader):
                self.forward(batch_data)
                log_dict = self.update()
                it += 1

                if self.model_ema and it % self.opt.model_ema_steps == 0:
                    self.accelerator.unwrap_model(self.model_ema).update_parameters(self.model)

                # update logger
                for k, v in log_dict.items():
                    if k not in logs:
                        logs[k] = v
                    else:
                        logs[k] += v
                
                if it % self.opt.log_every == 0 :                   
                    mean_loss = OrderedDict({})
                    for tag, value in logs.items():
                        mean_loss[tag] = value / self.opt.log_every
                    logs = OrderedDict()
                    print_current_loss(self.accelerator,start_time, it, mean_loss, epoch, inner_iter=i)
                    if self.accelerator.is_main_process:
                        self.writer.add_scalar("loss/motion_reconstruction", mean_loss['loss_mot_rec'], it)
                        if 'loss_physics_align' in mean_loss:
                            self.writer.add_scalar("loss/physics_align", mean_loss['loss_physics_align'], it)
                        if 'loss_text_align' in mean_loss:
                            self.writer.add_scalar("loss/text_align", mean_loss['loss_text_align'], it)
                    self.accelerator.wait_for_everyone()
                
                if it % self.opt.save_interval == 0 and self.accelerator.is_main_process: # 500
                    self.save(pjoin(self.opt.model_dir, 'latest.tar'), it)
                    self.save(pjoin(self.opt.model_dir, f'ckpt_{it}.tar'), it)
                self.accelerator.wait_for_everyone()


                if (self.scheduler is not None) and (it % self.opt.update_lr_steps == 0) :
                    self.scheduler.step()

        # Save the last checkpoint if it wasn't already saved.
        if it % self.opt.save_interval != 0 and self.accelerator.is_main_process:
            self.save(pjoin(self.opt.model_dir, 'latest.tar'), it)
            self.save(pjoin(self.opt.model_dir, f'ckpt_{it}.tar'), it)

        self.accelerator.wait_for_everyone()
        self.accelerator.print('FINISH')

 